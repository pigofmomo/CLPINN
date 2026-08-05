% BC标准格式
% p(x,t,u)+q(x,t)f(x,t,u,∂u/∂x)=0
function [pl,ql,pr,qr] = DiffReact_bc(xl,ul,xr,ur,t)
    pl = ul + 1;
    ql = 0;
    pr = ur + 1;
    qr = 0;
end