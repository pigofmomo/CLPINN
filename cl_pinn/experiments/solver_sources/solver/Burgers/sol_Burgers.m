function [u, time] = sol_Burgers(nu_temp)
    global nu;
    nu = nu_temp;
    x = linspace(-1,1,1000);
    t = linspace(0,1,500);
    % x = linspace(-1,1,400);
    % t = linspace(0,1,200);
    m = 0;
    tic;
    sol = pdepe(m,@Burgers_pde,@Burgers_ic,@Burgers_bc,x,t);
    
    u = sol(:,:,1);

    [xx, tt] = meshgrid(x,t);
    x2 = linspace(-1,1,200);
    t2 = linspace(0,1,100);
    [xx2, tt2] = meshgrid(x2,t2);
    
    u2 = interp2(xx,tt,u,xx2,tt2,'linear');
    
    u = u2;
    time = toc;
end