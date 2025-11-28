using MatrixDepot, SparseArrays, Random, LinearAlgebra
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

md = mdopen("LPnetlib/lp_afiro") # to download a particular matrix
problem = convert_matrixdepot(md)

function initialize_vars(problem::IplpProblem, epsilon=1e-6)
  @assert length(problem.lo) == length(problem.hi) # same number of constraints
  @assert all(problem.lo .<= problem.hi) # lo <= hi

  m, n = size(problem.A)
  x, t, g, h, s = ones(n), ones(n), ones(n), ones(n), ones(n)
  y, f, v, p, q = ones(m), ones(m), ones(m), ones(m), ones(m)
  return x, f, p, t, g, y, v, q, s, h
end

# To limit iterations
global iter = 0
# parameters: problem, x, f, p, t, g, y, v, q, s, h, delta = 0.1, r = 0.999
x, f, p, t, g, y, v, q, s, h = initialize_vars(problem)
global a = -10^7 .* ones(size(problem.b)) # lower bound of Ax
global mu = 10^7
global delta = 0.1
global r = 0.99
while (iter < 100)
  # Logs for problem
  println("iter = ", iter += 1)
  println("c'x = ", problem.c' * x)

  # Setup variables
  m, n = size(problem.A)
  F = Diagonal(f)
  P = Diagonal(p)
  T = Diagonal(t)
  G = Diagonal(g)
  V = Diagonal(v)
  Q = Diagonal(q)
  S = Diagonal(s)
  H = Diagonal(h)

  # slacks have been edited
  rho = problem.b - problem.A * x - f
  sigma = problem.c - problem.A' * y - s + h
  gamma = f' * v + p' * q + t' * s + g' * h
  println("gamma=", gamma)
  mu = delta * (gamma / (n + m))
  println("mu=", mu, "\n gamma/(n+m)=", gamma / (n + m))

  gamma_f = mu * inv(V) * ones(size(f)) - f
  gamma_q = mu * inv(P) * ones(size(q)) - q
  gamma_s = mu * inv(T) * ones(size(s)) - s
  gamma_h = mu * inv(G) * ones(size(h)) - h
  # print("gamma_f=", gamma_f, "\ngamma_q=", gamma_q, "\ngamma_s=", gamma_s, "\ngamma_h=", gamma_h)
  # print("problem.hi=", problem.hi)
  tau_hat = (problem.hi .* 1e-300) - x - t - T * inv(S) * gamma_s
  v_hat = -problem.lo + x - g - G * inv(H) * gamma_h
  alpha_hat = problem.b - a - f - p - P * inv(Q) * gamma_q
  beta_hat = -y - q + v + V * inv(F) * gamma_f
  # print("tau_hat=", tau_hat, "\nv_hat=", v_hat, "\nalpha_hat=", alpha_hat, "\nbeta_hat=", beta_hat)

  D = S * inv(T) + H * inv(G)
  E = V * inv(F) + Q * inv(P)
  # println("D=", D, "\nE=", E)

  # Solve for delta_x and delta_y:
  rhs = [rho - inv(E) * (beta_hat + Q * inv(P) * alpha_hat);
         sigma + S * inv(T) * tau_hat - H * inv(G) * v_hat]
  lhs = [-inv(E)     problem.A;
         problem.A'  D]
  solution = lhs \ rhs
  println("solution=", solution)
  delta_y = solution[1:m]
  delta_x = solution[m+1:end]
  println("delta_x=", delta_x, "\ndelta_y=", delta_y)
  
  # # Compute right-hand side
  # rhs_1 = rho - inv(E) * (beta_hat + Q * inv(P) * alpha_hat)
  # rhs_2 = sigma + S * inv(T) * tau_hat - H * inv(G) * v_hat
  # rhs = [rhs_1; rhs_2]
  
  # # Create the coeff matrix
  # coef_11 = -inv(E)
  # coef_12 = problem.A
  # coef_21 = problem.A'
  # coef_22 = D
  # coef = [coef_11 coef_12; coef_21 coef_22]
  
  # solution = coef \ rhs
  # delta_y = solution[1:m]
  # delta_x = solution[(m+1):(m+n)]

  # println("delta_x=", delta_x, "\ndelta_y=", delta_y)

  delta_f = inv(E) * (beta_hat + Q * inv(P) * alpha_hat - delta_y)

  delta_s = - S * inv(T) * (tau_hat - delta_x)
  delta_h = - H * inv(G) * (v_hat + delta_x)
  delta_q = - Q * inv(P) * (alpha_hat - delta_f)

  delta_v = V * inv(F) * (gamma_f - delta_f)
  delta_p = P * inv(Q) * (gamma_q - delta_q)
  delta_g = G * inv(H) * (gamma_h - delta_h)
  delta_t = T * inv(S) * (gamma_s - delta_s)

  # println("delta_f=", delta_f, "\ndelta_s=", delta_s, "\ndelta_h=", delta_h, "\ndelta_q=", delta_q, "\ndelta_v=", delta_v, "\ndelta_p=", delta_p, "\ndelta_g=", delta_g, "\ndelta_t=", delta_t)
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
    maximum(ratio_h)
  ])
  print("max_ratio=", max_ratio, "\n")
  theta = min(1.0, r * (1 / max_ratio))
  println("theta=", theta, "\n theta * delta_x" , theta * delta_x)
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
  # print("x=", x, "\ny=", y, "\nf=", f, "\nv=", v, "\np=", p, "\nq=", q, "\nt=", t, "\ns=", s, "\ng=", g, "\nh=", h, "\n")
  println("x=", x, "\ntheta=", theta)
end

tol = 1e-6
println("Dimensions:")
println("x: ", length(x), ", f: ", length(f), ", p: ", length(p))
println("t: ", length(t), ", g: ", length(g), ", y: ", length(y))
println("v: ", length(v), ", q: ", length(q), ", s: ", length(s))
println("h: ", length(h), ", a: ", length(a))

# Check bounds
if !all(problem.lo .<= x)
  println("Failed: Lower bounds violation")
  println("Violations at: ", findall(problem.lo .> x))
end

if !all(x .<= problem.hi)
  println("Failed: Upper bounds violation")
  println("Violations at: ", findall(x .> problem.hi))
end

# Check primal feasibility
if !all(abs.(problem.A * x + f - problem.b) .<= tol)
  println("Failed: Primal constraint Ax + f = b")
  println("Max violation: ", maximum(abs.(problem.A * x + f - problem.b)))
end

if !all(abs.(f + p - problem.b + a) .<= tol)
  println("Failed: Constraint f + p = b - a")
  println("Max violation: ", maximum(abs.(f + p - problem.b + a)))
end

if !all(abs.(x + t - problem.hi) .<= tol)
  println("Failed: Constraint x + t = u (upper bound)")
  println("Max violation: ", maximum(abs.(x + t - problem.hi)))
end

if !all(abs.(-x + g + problem.lo) .<= tol)
  println("Failed: Constraint -x + g = -l (lower bound)")
  println("Max violation: ", maximum(abs.(-x + g + problem.lo)))
end

# Check dual feasibility
if !all(abs.(problem.A' * y + s - h - problem.c) .<= tol)
  println("Failed: Dual constraint A'y + s - h = c")
  println("Max violation: ", maximum(abs.(problem.A' * y + s - h - problem.c)))
end

if !all(abs.(y + q - v) .<= tol)
  println("Failed: Constraint y + q - v = 0")
  println("Max violation: ", maximum(abs.(y + q - v)))
end

# Check complementarity conditions - element-wise multiplication instead of matrix multiplication
# This avoids dimension mismatch errors
if length(f) == length(v)
  if !all(abs.(f .* v .- mu) .<= tol)
    println("Failed: Complementarity f .* v = μ")
    println("Max violation: ", maximum(abs.(f .* v .- mu)))
  end
else
  println("Skipping FV check - dimension mismatch: f(", length(f), ") vs v(", length(v), ")")
end

if length(p) == length(q)
  if !all(abs.(p .* q .- mu) .<= tol)
    println("Failed: Complementarity p .* q = μ")
    println("Max violation: ", maximum(abs.(p .* q .- mu)))
  end
else
  println("Skipping PQ check - dimension mismatch: p(", length(p), ") vs q(", length(q), ")")
end

if length(t) == length(s)
  if !all(abs.(t .* s .- mu) .<= tol)
    println("Failed: Complementarity t .* s = μ")
    println("Max violation: ", maximum(abs.(t .* s .- mu)))
  end
else
  println("Skipping TS check - dimension mismatch: t(", length(t), ") vs s(", length(s), ")")
end

if length(g) == length(h)
  if !all(abs.(g .* h .- mu) .<= tol)
    println("Failed: Complementarity g .* h = μ")
    println("Max violation: ", maximum(abs.(g .* h .- mu)))
  end
else
  println("Skipping GH check - dimension mismatch: g(", length(g), ") vs h(", length(h), ")")
end