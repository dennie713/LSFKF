clc;clear;
%% load data
data=load('data4.txt');
pos_cmd1=data(:,1);
pos_cmd2=data(:,2);
vel_cmd1=data(:,3);
vel_cmd2=data(:,4);
tor_cmd1=data(:,5);
tor_cmd2=data(:,6);
acc_cmd1=[0;(vel_cmd1(3:end)-vel_cmd1(1:(end-2)))/(2*0.001);0];
acc_cmd2=[0;(vel_cmd2(3:end)-vel_cmd2(1:(end-2)))/(2*0.001);0];
pos_exp1=data(:,7);
pos_exp2=data(:,8);
vel_exp1=data(:,9);
vel_exp2=data(:,10);
tor_exp1=data(:,11);
tor_exp2=data(:,12);
%% 定義A C
T=0.001;
% A= [1,0,0,0,T;...       % x(k)
%         1,0,0,0,0;...       % x(k-1)
%         0,1,0,0,0;...       % x(k-2)
%         0,0,1,0,0;...       % x(k-3)
%         0.3/T,0.1/T,-0.1/T,-0.3/T,0];                   % v(k)
A= [1,0,0,0,0,0,0,0,T,0.5*T^2;...       % x(k)
    1,0,0,0,0,0,0,0,0,0;...       % x(k-1)
    0,1,0,0,0,0,0,0,0,0;...       % x(k-2)
    0,0,1,0,0,0,0,0,0,0;...       % x(k-3)
    0,0,0,1,0,0,0,0,0,0;           % x(k-4)
    0,0,0,0,1,0,0,0,0,0;           % x(k-5)
    0,0,0,0,0,1,0,0,0,0;           % x(k-6)
    0,0,0,0,0,0,1,0,0,0;           % x(k-7)
    0.3750/T,0.1011905/T,-0.0892857/T,-0.1964286/T,-0.2202381/T,-0.1607143/T,-0.0178571/T,0.2083333/T,0,0; % v(k)
    0.0833/T/T,0.0119/T/T,-0.0357/T/T,-0.0595/T/T,-0.0595/T/T,-0.0357/T/T,0.0119/T/T,0.0833/T/T,0,0];                     % a(k)
%  C=[1,0,0,0,0;...
%        0,1,0,0,0;...
%        0,0,1,0,0;...
%        0,0,0,1,0];
C=[1,0,0,0,0,0,0,0,0,0;...
   0,1,0,0,0,0,0,0,0,0;...
   0,0,1,0,0,0,0,0,0,0;...
   0,0,0,1,0,0,0,0,0,0;
   0,0,0,0,1,0,0,0,0,0;...
   0,0,0,0,0,1,0,0,0,0;...
   0,0,0,0,0,0,1,0,0,0;...
   0,0,0,0,0,0,0,1,0,0];
Vel=0;
Acc=0;
R = eye(8)*0.0001;
P=eye(10);
Q=eye(10)*0.1;
N=20000;
x_hat_history = zeros(10, N); % Store state estimates
for k=1:20000
%     x=[pos_cmd1(k+3);pos_cmd1(k+2);pos_cmd1(k+1);pos_cmd1(k);Vel];
    x=[pos_cmd1(k+7);pos_cmd1(k+6);pos_cmd1(k+5);pos_cmd1(k+4);pos_cmd1(k+3);pos_cmd1(k+2);pos_cmd1(k+1);pos_cmd1(k);Vel;Acc];
    x_hat_pred = A*x;
    P_pred = A * P * A' + Q;
    disp(size(P_pred * C'));
    F = C * P_pred * C' + R;
    disp(size(F));
    K = P_pred * C' / (C * P_pred * C' + R); % Kalman gain
%     y_measurements=[pos_cmd1(k+4);pos_cmd1(k+3);pos_cmd1(k+2);pos_cmd1(k+1)];
    y_measurements=[pos_cmd1(k+8);pos_cmd1(k+7);pos_cmd1(k+6);pos_cmd1(k+5);pos_cmd1(k+4);pos_cmd1(k+3);pos_cmd1(k+2);pos_cmd1(k+1)];
    x_hat = x_hat_pred + K * (y_measurements- C * x_hat_pred);
    Vel=x_hat(9);
    Acc=x_hat(10);
    P = (eye(size(A)) - K * C) * P_pred;
    x_hat_history(:, k) = x_hat;
end
figure(1)
plot(x_hat_history(9,:));
hold on
plot(vel_exp1(8:20008));
legend("V_{hat}","V_{LSF}")

figure(2)
plot(x_hat_history(10,:));
hold on
plot(acc_cmd1(8:20008));
legend("A_{hat}","A_{CMD}")

figure(3)
subplot(2,1,1)
plot(x_hat_history(9,:));
title("V_{estimate}")
xlim([0,20000]);
subplot(2,1,2)
plot(vel_exp1(8:20008));
title("V_{LSF}");
xlim([0,20000]);

figure(4)
subplot(2,1,1)
plot(x_hat_history(10,:));
title("A_{estimate}")
xlim([0,20000]);
subplot(2,1,2)
plot(acc_cmd1(8:20008));
title("A_{CMD}");
xlim([0,20000]);

figure(5)
plot(x_hat_history(10,:));
title("A_{estimate}")
xlim([0,20000]);
hold on
plot(acc_cmd1(8:20008));
title("A_{CMD}");
xlim([0,20000]);

   