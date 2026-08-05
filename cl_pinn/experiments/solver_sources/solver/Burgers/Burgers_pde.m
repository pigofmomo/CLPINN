% 标准格式
% c(x,t,u,∂u/∂x) ∂u/∂t = x^−m ∂( x^m f(x,t,u,∂u/∂x) )/∂x + s(x,t,u,∂u/∂x).
% 要用x,t,u, dudx 表示3个参数: c, f, s 
% Burgers方程:
% ∂u/∂t = ∂( -1/2*u.^2 + nu/pi*dudx )/∂x
function [c,f,s] = Burgers_pde(x,t,u,dudx)
    % nu = 0.01;
    global nu;
    c = 1;
    f = -1/2*u.^2 + nu/pi*dudx;
    s = 0;
end