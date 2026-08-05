function [u, time] = sol_DiffusionReaction1d(nu_temp, rho_temp)
    global nu rho;
    nu = nu_temp;
    rho = rho_temp;
    x = linspace(-1,1,1000);
    t = linspace(0,1,500);
    m = 0;
    tic;
    sol = pdepe(m,@DiffReact_pde,@DiffReact_ic,@DiffReact_bc,x,t);

    u = sol(:,:,1);

    [xx, tt] = meshgrid(x,t);
    x2 = linspace(-1,1,201);
    t2 = linspace(0,1,101);
    [xx2, tt2] = meshgrid(x2,t2);

    u2 = interp2(xx,tt,u,xx2,tt2,'linear');

    u = u2;
    time = toc;
end