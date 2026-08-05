x = linspace(-1,1,100);
t = linspace(0,1,50);
m = 0;

global nu rho;
nu = 0.1;
rho = 3;

tic;
sol = pdepe(m,@DiffReact_pde,@DiffReact_ic,@DiffReact_bc,x,t);
time = toc;

u = sol(:,:,1);

surf(x,t,u)
xlabel('Distance x')
ylabel('Time t')