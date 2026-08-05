% 标准格式
% c(x,t,u,∂u/∂x) ∂u/∂t = x^−m ∂( x^m f(x,t,u,∂u/∂x) )/∂x + s(x,t,u,∂u/∂x).
% 要用x,t,u, dudx 表示3个参数: c, f, s 
% Burgers方程:
% ∂u/∂t = ∂( nu*dudx )/∂x + rho*u*(1-u)
function [c,f,s] = DiffReact_pde(x,t,u,dudx)
    % nu = 0.001;
    % rho = 5;
    global nu rho;
    c = 1;
    f = nu * dudx;
    s = rho * (u - u^3);
end