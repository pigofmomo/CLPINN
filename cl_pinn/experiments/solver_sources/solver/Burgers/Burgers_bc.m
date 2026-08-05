% BC标准格式
% p(x,t,u)+q(x,t)f(x,t,u,∂u/∂x)=0
function [pl,ql,pr,qr] = Burgers_bc(xl,ul,xr,ur,t)
    pl = ul;
    ql = 0;
    pr = ur;
    qr = 0;
end