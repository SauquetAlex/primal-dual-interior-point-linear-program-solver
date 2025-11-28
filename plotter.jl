# import Pkg
# Pkg.add("MatrixDepot") # Uncomment to download packages
# Pkg.add("SparseArrays")
# Pkg.add("LinearAlgebra")
# Pkg.add("Printf")

using MatrixDepot, SparseArrays, LinearAlgebra, Printf, Plots


# Given problem structs/functions
mutable struct IplpSolution
	x::Vector{Float64} # the solution vector 
	flag::Bool         # a true/false flag indicating convergence or not
	cs::Vector{Float64} # the objective vector in standard form
	As::SparseMatrixCSC{Float64} # the constraint matrix in standard form
	bs::Vector{Float64} # the right hand side (b) in standard form
	xs::Vector{Float64} # the solution in standard form
	lam::Vector{Float64} # the solution lambda in standard form
	s::Vector{Float64} # the solution s in standard form
end

mutable struct IplpProblem
	c::Vector{Float64}
	A::SparseMatrixCSC{Float64}
	b::Vector{Float64}
	lo::Vector{Float64}
	hi::Vector{Float64}
end

function convert_matrixdepot(P::MatrixDepot.MatrixDescriptor)
	# key_base = sort(collect(keys(mmmeta)))[1]
	return IplpProblem(
		vec(P.c), P.A, vec(P.b), vec(P.lo), vec(P.hi))
end


# Helper functions

function make_full_rank(A::SparseMatrixCSC{Float64})
	m, n = size(A)
	r = rank(A)

	# A is full rank
	if r == m
		return A, 1:m, 1:n
	end

	# Only row reduce. Column reduction would lose variables
	F_qr = qr(Matrix(A'), Val(true))
	row_indices = F_qr.p[1:r]
	A_reduced = A[row_indices, :]

	return A_reduced, row_indices, 1:n
end
function simplify_problem(problem::IplpProblem)
	A_full, row_indices, col_indices = make_full_rank(problem.A)

	adjusted_problem = IplpProblem(
		problem.c,
		A_full,
		problem.b[row_indices],
		problem.lo,
		problem.hi,
	)

	return adjusted_problem
end

function initialize_vars(problem::IplpProblem)
	@assert length(problem.lo) == length(problem.hi) # same number of constraints
	@assert all(problem.lo .<= problem.hi) # lo <= hi

	problem = simplify_problem(problem) # Lower rank
	A = problem.A
	c = -problem.c # because we are maximizing
	b = problem.b
	u = problem.hi
	l = problem.lo

	m, n = size(A)


	for i in 1:n
		if u[i] > 1e32 # Max reasonable upper limit
			u[i] = 1e32
		end
	end

	for i in 1:m
		if l[i] < 0 # Min reasonable lower limit (since x >= 0)
			l[i] = 0
		end
	end

	x, t, g, h, s = ones(n), ones(n), ones(n), ones(n), ones(n)
	y, f, v, p, q = ones(m), ones(m), ones(m), ones(m), ones(m)
	return A, c, b, u, l, x, f, p, t, g, y, v, q, s, h
end

function check_optimal(soln::IplpSolution; tol = 1e-8)
	c_s = soln.cs
	A_s = soln.As
	b_s = soln.bs
	x_s = soln.xs
	lam = soln.lam
	s_s = soln.s

	return (all[
	all(c_s - A_s' * lam - s_s .< tol), # c - A' * lambda - s = 0
	x_s' * s_s < tol, # x' * s = 0
	all(abs.(A_s * x_s - b_s) .< tol), # A * x - b = 0
	minimum(s_s .+ tol) >= 0, # s >= 0
	minimum(x_s .+ tol) >= 0	# x >= 0
	])
end


"""
soln = iplp(Problem,tol) solves the linear program:

	minimize c'*x where Ax = b and lo <= x <= hi

where the variables are stored in the following struct:

	Problem.A
	Problem.c
	Problem.b   
	Problem.lo
	Problem.hi

and the IplpSolution contains fields

  [x,flag,cs,As,bs,xs,lam,s]

which are interpreted as   
a flag indicating whether or not the
solution succeeded (flag = true => success and flag = false => failure),

along with the solution for the problem converted to standard form (xs):

  minimize cs'*xs where As*xs = bs and 0 <= xs

and the associated Lagrange multipliers (lam, s).

This solves the problem up to 
the duality measure (xs'*s)/n <= tol and the normalized residual
abs([As'*lam + s - cs; As*xs - bs; xs.*s])/norm([bs;cs]) <= tol
and fails if this takes more than maxit iterations.
"""
function iplp(Problem, tol = 1e-8; maxit = 1000, verbose = false, name="unknown")

	original_problem = Problem
	# To limit iterations
	iter = 0
	A, c, b, u, l, x, f, p, t, g, y, v, q, s, h = initialize_vars(Problem)
	a = b # We want equality, so a <= Ax <= b -> Ax = b
	mu = 10^7 # starting mu (called tau in lectures)
	# Hyperparameters:
	delta = 0.1
	r = 0.99

	m, n = size(A)
	e_m = ones(m)
	e_n = ones(n)

	converged = false

	# Add these lines to track values for plotting
	mu_values = Float64[]
	obj_values = Float64[]
	iteration_count = Int[]


	while (iter < maxit)
		push!(mu_values, mu)
		current_obj = original_problem.c' * x
		push!(obj_values, current_obj)
		push!(iteration_count, iter)



		# Logs for problem
		if (verbose)
			println("iter = ", iter)
			println("c'x = ", original_problem.c' * x)
		end

		# Setup variables
		m, n = size(A)
		F = Diagonal(f)
		P = Diagonal(p)
		T = Diagonal(t)
		G = Diagonal(g)
		V = Diagonal(v)
		Q = Diagonal(q)
		S = Diagonal(s)
		H = Diagonal(h)

		# slacks have been edited
		rho = b - A * x - f
		sigma = c - A' * y - s + h
		gamma = f' * v + p' * q + t' * s + g' * h
		mu = delta * (gamma / (n + m)) # Setup mu as the average of the non-complementarity * delta (delta is to avoid converging too quickly)
		if (verbose)
			println("mu=", mu)
		end

		gamma_f = mu * inv(V) * e_m - f
		gamma_q = mu * inv(P) * e_m - q
		gamma_s = mu * inv(T) * e_n - s
		gamma_h = mu * inv(G) * e_n - h

		tau_hat = (u) - x - t - T * inv(S) * gamma_s
		v_hat = -l + x - g - G * inv(H) * gamma_h
		alpha_hat = b - a - f - p - P * inv(Q) * gamma_q
		beta_hat = -y - q + v + V * inv(F) * gamma_f

		D = S * inv(T) + H * inv(G) + I * mu * 1e-3
		E = V * inv(F) + Q * inv(P) + I * mu * 1e-3

		# Solve for delta_x and delta_y:
		rhs = [rho - inv(E) * (beta_hat + Q * inv(P) * alpha_hat);
			sigma + S * inv(T) * tau_hat - H * inv(G) * v_hat]
		lhs = [    -inv(E)     A;
			A'  D]
		solution = lhs \ rhs

		delta_y = solution[1:m]
		delta_x = solution[m+1:end]


		delta_f = inv(E) * (beta_hat + Q * inv(P) * alpha_hat - delta_y)

		delta_s = -S * inv(T) * (tau_hat - delta_x)
		delta_h = -H * inv(G) * (v_hat + delta_x)
		delta_q = -Q * inv(P) * (alpha_hat - delta_f)

		delta_v = V * inv(F) * (gamma_f - delta_f)
		delta_p = P * inv(Q) * (gamma_q - delta_q)
		delta_g = G * inv(H) * (gamma_h - delta_h)
		delta_t = T * inv(S) * (gamma_s - delta_s)

		ratio_f = -delta_f ./ f
		ratio_p = -delta_p ./ p
		ratio_t = -delta_t ./ t
		ratio_g = -delta_g ./ g
		ratio_v = -delta_v ./ v
		ratio_q = -delta_q ./ q
		ratio_s = -delta_s ./ s
		ratio_h = -delta_h ./ h

		max_ratio = maximum([
			maximum(ratio_f),
			maximum(ratio_p),
			maximum(ratio_t),
			maximum(ratio_g),
			maximum(ratio_v),
			maximum(ratio_q),
			maximum(ratio_s),
			maximum(ratio_h),
		])

		theta = min(1.0, r * (1 / max_ratio))

		x += theta * delta_x
		y += theta * delta_y
		f += theta * delta_f
		v += theta * delta_v
		p += theta * delta_p
		q += theta * delta_q
		t += theta * delta_t
		s += theta * delta_s
		g += theta * delta_g
		h += theta * delta_h

		if (mu < 1e-13) # picked to ensure that all reasonable tolerances are accounted for.
			converged = true
			break
		end

		iter += 1

		if length(mu_values) > 1  # Only plot if we have data points
			# Extract problem name for the plot title and filename
			problem_name = name
			
			# Create a plot with c'x on the left y-axis (primary axis)
			p1 = plot(iteration_count, abs.(obj_values), 
					label="c'x", 
					title="Convergence Plot for $problem_name",
					xlabel="Iteration", 
					ylabel="Objective Value (log scale)",
					yaxis=:log10,
					lw=2,
					legend=:topleft,
					color=:blue)
			
			# Create a twin plot with mu on the right y-axis (secondary axis)
			p2 = twinx(p1)
			plot!(p2, iteration_count, mu_values, 
					label="μ", 
					ylabel="Barrier Parameter μ (log scale)",
					yaxis=:log10,
					lw=2,
					legend=:topright,
					color=:red)
			
			# Save the combined plot
			savefig(p1, "$problem_name.png")
			
			if verbose
					println("Plot saved as $problem_name.png")
			end
		end


		if (verbose)
			println("-------------------------------------")
		end

	end

	if (mu > 1)
		if (verbose)
			println("This is likely not going to converge. Problem is likely infeasible.")
		end
	elseif (mu > 1e-13)
		if (verbose)
			println("Problem didn't converge within ", iter, " iterations. It would likely benefint from additonal iterations.")
		end
	end

	# Most of the solution doesn't apply as the primal-dual central path following method. Not class methods. To that end, claiming a "standard form" doesn't quite make sense as the standard for LP differs between books and classes. 

	xs = [x; t; g]  # Primary variable and slacks for box constraints
	lambda = [-y; -s; -h]  # Combine all dual variables

	As = [A zeros(size(A,1), n) zeros(size(A,1), n);  # Ax = b
				I(n) Matrix(I, n, n) zeros(n, n);           # x + t = u
				-I(n) zeros(n, n) Matrix(I, n, n)]          # -x + g = -l
	bs = [b; u; -l]
	cs = [-c; zeros(n); zeros(n)]
	ss = c_s - A_s' * lam

	solution = IplpSolution(
		x,
		converged,
		cs,
		As,
		bs,
		xs,
		lambda,
		ss,
	)

	return solution
end


# To use

if (true)
	name = "LPnetlib/lp_fit1d"
	filename = occursin('\\', name) ? split(name, '\\')[end] : 
              (occursin('/', name) ? split(name, '/')[end] : name)
	md = mdopen(name) # to download a particular matrix
	problem = convert_matrixdepot(md)
	tol = 1e-8
	sol = iplp(problem, tol; maxit = 10000, verbose = true, name=filename)

	if (sol.flag) # Set to 7 siginificant digits like LPnetlib problems
		println("Converged")
		formatted_x = ["$(Printf.@sprintf("%.7e", xi))" for xi in sol.x]
		println("X solution: [", join(formatted_x, ", "), "]")
		@printf("Objective: %.8e\n", sol.cs' * sol.xs)

	else
		println("Did not converge")
	end
end

# To test

function test_problem(name, feasible, solution; tol = 1e-8, maxit = 1000)

	println("\n==== Testing $name ====")
	filename = occursin('\\', name) ? split(name, '\\')[end] : 
						(occursin('/', name) ? split(name, '/')[end] : name)

	md = mdopen(name)
	local problem = convert_matrixdepot(md)

	sol = iplp(problem, tol; maxit = maxit, verbose = false, name=filename)

	if (!feasible && sol.flag)
		println("Failed to detect infeasibility")
		return false
	elseif (feasible && !sol.flag)
		println("Failed to detect feasibility")
		return false
	end

  if (!sol.flag && !feasible)
    println("Correctly detected infeasibility")
    return true
  end

	obj_str = @sprintf("%.7e", sol.cs' * sol.xs)
	expected_str = @sprintf("%.7e", solution)

	if (obj_str != expected_str)
		println("Incorrect objective value: expected $expected_str, got $obj_str")
		return false
	end

	println("Passed $name test")
	return true
end

# To test class provided problems
if (false)
	println("Starting tests:")
	test_problem("LPnetlib/lp_afiro", true, -4.6475314e02)
	test_problem("LPnetlib/lp_brandy", true, 1.5185099e03)
	test_problem("LPnetlib/lp_fit1d", true, -9.1463780924e03)
	test_problem("LPnetlib/lp_adlittle", true, 2.2549496e05)
	test_problem("LPnetlib/lp_agg", true, -3.5991767287e07)
	test_problem("LPnetlib/lp_ganges", true, -1.0958636356e05) # Expected to not pass. My solver gets the same as CPLEX(Spark). See: https://sparse.tamu.edu/LPnetlib/lp_ganges
	test_problem("LPnetlib/lp_stocfor1", true, -4.1131976219e04)
  test_problem("LPnetlib/lp_25fv47", true, 5.5018458883e03)
  test_problem("LPnetlib/lpi_chemcom", false, 0.0)
	println("Done testing")
end

if (false) # Stress testing with large problems or difficult problems. THESE MAY TAKE A LONG TIME to run (lots of non-zero constraints, large matrices, etc.)
  # Increase maxit to get most accurate results
 	println("Starting tests:")
  # test_problem("LPnetlib/lp_scfxm2", true, 3.6660261565e04; maxit = 1000)
  # test_problem("LPnetlib/lp_shell", true, 1.2088253460e09; maxit = 1000)

  # Difficult test; prepare for long run time (~60 minutes) due to large number of nonzero entries... Uncomment to test
  # test_problem("LPnetlib/lp_maros_r7", true, 1.4971851665e06; maxit = 10000)
	# test_problem("LPnetlib/lp_osa_14", true, 1.1064628e06; maxit = 10000)
  # test_problem("LPnetlib/lp_pds_10", true, 2.6727095e10; maxit = 10000)
  test_problem("LPnetlib/lp_qap15", true, 1.0409940410e03; maxit = 10000)
  test_problem("LPnetlib/lpi_ceria3d", false, 0.0; maxit = 10000)
 	println("Done testing")
end

# Alexandre Sauquet