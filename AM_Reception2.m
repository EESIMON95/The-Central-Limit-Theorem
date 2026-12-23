clear; clc; close all;

A = 1;
fm = 1e3;
fc = 100e3;
mu = 0.60;
Rs = 50;
Vd = 0;
samplesPerCarrier = 100;
warmupCycles = 3;
measurementCycles = 3;

R_values = logspace(3,5,21);
C_values = logspace(-10,-7,41);
R_reference = 10e3;

assert(A>0 && fm>0 && fc>fm && mu>0 && mu<1 && Rs>0 ...
    && Vd>=0 && samplesPerCarrier>=40, 'Check the input parameters.');
assert(all(R_values>0) && all(C_values>0), 'R and C must be positive.');

wm = 2*pi*fm;
wc = 2*pi*fc;
Tc = 1/fc;
Tm = 1/fm;
tau_carrier = 1/wc;
tau_message = 1/wm;
tau_limit = sqrt(1-mu^2)/(mu*wm);
dt = 1/(fc*samplesPerCarrier);
t = 0:dt:(warmupCycles+measurementCycles)*Tm;
message = A*mu*cos(wm*t);
envelope = A + message;
vin = envelope.*cos(wc*t);
tmid = (t(1:end-1)+t(2:end))/2;
vinMid = A*(1+mu*cos(wm*tmid)).*cos(wc*tmid);
keep = t >= warmupCycles*Tm - dt/10;
tPlot = (t(keep)-t(find(keep,1)))*1e3;

fprintf('AM Envelope Detector Homework\n');
fprintf('fc = %.1f kHz, fm = %.1f kHz, mu = %.3f\n',fc/1e3,fm/1e3,mu);
fprintf('1/wc = %.3f us; Tc = %.3f us; 1/wm = %.3f us\n',...
    tau_carrier*1e6,Tc*1e6,tau_message*1e6);
fprintf('Diagonal clipping limit RC <= %.3f us\n',tau_limit*1e6);

[RR,CC] = ndgrid(R_values,C_values);
Rd = RR;
Req = (Rs.*RR)./(Rs+RR);
tauD = Rd.*CC;
tauC = Req.*CC;
alpha = RR./(RR+Rs);

v = alpha.*max(vin(1)-Vd,0);
squaredError = zeros(size(RR));
sumErr = zeros(size(RR));
nScore = 0;
ed = exp(-dt./tauD);
ec = exp(-dt./tauC);
for k = 1:numel(vinMid)
    v = detectorStep(v,vinMid(k)-Vd,dt,tauC,tauD,alpha,ed,ec);
    if keep(k+1)
        err = v-envelope(k+1);
        squaredError = squaredError+err.^2;
        sumErr = sumErr+err;
        nScore = nScore+1;
    end
end
MSE = squaredError/nScore;
messageMSE = max(MSE-(sumErr/nScore).^2,0);
RMSE = sqrt(MSE);

feasible = tauD <= tau_limit;
assert(any(feasible(:)), 'No feasible R/C pair: expand the sweep.');
objective = MSE;
objective(~feasible) = Inf;
[bestMSE,idx] = min(objective(:));
Ropt = RR(idx);
Copt = CC(idx);
tauDopt = tauD(idx);
tauCopt = tauC(idx);
bestMessageRMSE = sqrt(messageMSE(idx));

fprintf('\n--- OPTIMUM FROM PARAMETER SWEEP ---\n');
fprintf('Ropt = %.4f kOhm\n',Ropt/1e3);
fprintf('Copt = %.4f nF\n',Copt*1e9);
fprintf('tau_charge = %.4f us\n',tauCopt*1e6);
fprintf('tau_discharge = %.4f us\n',tauDopt*1e6);
fprintf('Envelope RMSE = %.6f V; MSE = %.8g V^2\n',sqrt(bestMSE),bestMSE);
fprintf('DC-removed message RMSE = %.6f V\n',bestMessageRMSE);
fprintf('Check: RC/(1/wc) = %.2f, RC/clipping-limit = %.3f\n',...
    tauDopt/tau_carrier,tauDopt/tau_limit);
if Ropt == R_values(1) || Ropt == R_values(end) || ...
        Copt == C_values(1) || Copt == C_values(end)
    fprintf('NOTE: optimum lies on a search-grid boundary.\n');
    fprintf('Expand the permitted component range to explore further.\n');
end

Rcases = [R_reference R_reference R_reference Ropt];
Ccases = [0.2*Tc/R_reference, ...
    0.5*min(tau_limit,tau_message)/R_reference, ...
    3*tau_limit/R_reference, Copt];
caseNames = {'Small RC: carrier ripple','Intermediate RC',...
    'Large RC: diagonal clipping','Optimum RC from sweep'};
Y = detectorTrace(vin,vinMid,dt,Rcases,Ccases,Rs,Vd);
E = envelope(keep);
S = vin(keep);
M = message(keep);
Yp = Y(keep,:);
caseMSE = mean((Yp-repmat(E(:),1,numel(Rcases))).^2,1);
caseTauD = Rcases.*Ccases;
caseTauC = (Rs.*Rcases./(Rs+Rcases)).*Ccases;
results = table(caseNames(:),Rcases(:)/1e3,Ccases(:)*1e9,...
    caseTauC(:)*1e6,caseTauD(:)*1e6,sqrt(caseMSE(:)),...
    'VariableNames',{'Case','R_kOhm','C_nF','TauCharge_us',...
    'TauDischarge_us','EnvelopeRMSE_V'});
disp(results);

figure('Name','AM reception - RC comparison','Color','w');
subplot(3,2,[1 2]);
plot(tPlot,S,'Color',[0.62 0.67 0.73]); hold on;
plot(tPlot,E,'k--','LineWidth',1.5);
plot(tPlot,-E,'k--','LineWidth',1);
grid on; title('Received AM signal and theoretical envelope');
xlabel('Time (ms)'); ylabel('Voltage (V)');
legend('AM input','Envelope','Location','best');
xlim([0,min(2*Tm*1e3,tPlot(end))]);

for j=1:4
    subplot(3,2,j+2);
    plot(tPlot,S,'Color',[0.78 0.80 0.83]); hold on;
    plot(tPlot,E,'k--','LineWidth',1.5);
    plot(tPlot,Yp(:,j),'b','LineWidth',1.3);
    grid on;
    title(sprintf('%s | RC = %.1f us',caseNames{j},caseTauD(j)*1e6));
    xlabel('Time (ms)'); ylabel('Voltage (V)');
    xlim([0,min(2*Tm*1e3,tPlot(end))]);
    legend('AM input','Ideal envelope','Detector output','Location','best');
end

figure('Name','R-C optimization','Color','w');
subplot(1,2,1);
imagesc(log10(C_values*1e9),log10(R_values/1e3),log10(max(RMSE,1e-12)));
axis xy; hold on;
contour(log10(C_values*1e9),log10(R_values/1e3),double(feasible),...
    [0.5 0.5],'w--','LineWidth',1.3);
plot(log10(Copt*1e9),log10(Ropt/1e3),'wp','MarkerFaceColor','r','MarkerSize',12);
set(gca,'XTick',-1:2,'XTickLabel',{'0.1','1','10','100'},...
    'YTick',0:2,'YTickLabel',{'1','10','100'});
xlabel('Capacitance C (nF)'); ylabel('Resistance R (kOhm)');
title('Envelope error across R and C');
cb=colorbar; ylabel(cb,'log10(RMSE / V)');
legend('Clipping bound','Grid optimum','Location','best');

subplot(1,2,2);
[~,ir]=min(abs(R_values-R_reference));
semilogx(tauD(ir,:)*1e6,RMSE(ir,:),'o-','LineWidth',1.3);
hold on; grid on;
yl=ylim;
plot([tau_limit tau_limit]*1e6,yl,'r--','LineWidth',1.4);
title(sprintf('Error vs RC at R = %.2f kOhm',R_values(ir)/1e3));
xlabel('Discharge time constant RC (us)'); ylabel('Envelope RMSE (V)');
legend('RMSE','Theoretical clipping bound','Location','best');

vbest = Yp(:,4);
recovered = vbest-mean(vbest);
mOriginal = M(:)-mean(M);
figure('Name','Recovered message and charging detail','Color','w');
subplot(2,1,1);
plot(tPlot,mOriginal,'k--','LineWidth',1.6); hold on;
plot(tPlot,recovered,'b','LineWidth',1.3);
grid on; xlabel('Time (ms)'); ylabel('Voltage (V)');
title('Recovered baseband message after DC removal');
legend('Original message','Recovered message','Location','best');

subplot(2,1,2);
near = tPlot <= 5*Tc*1e3;
plot(tPlot(near)*1e3,S(near),'Color',[0.60 0.64 0.70]); hold on;
plot(tPlot(near)*1e3,E(near),'k--','LineWidth',1.5);
plot(tPlot(near)*1e3,vbest(near),'b','LineWidth',1.5);
grid on; xlabel('Time (us)'); ylabel('Voltage (V)');
title(sprintf('Charging and discharging detail: tau_c=%.2f us, tau_d=%.2f us',...
    tauCopt*1e6,tauDopt*1e6));
legend('AM input','Envelope','Detector output','Location','best');

function vnew = detectorStep(v,g,dt,tauC,tauD,alpha,ed,ec)
    vnew = v.*ed;
    on = g>v;
    if any(on(:))
        vs = alpha(on).*g;
        vnew(on) = vs+(v(on)-vs).*ec(on);
    end
    crossing = ~on & g>0 & vnew<g;
    if any(crossing(:))
        tx = tauD(crossing).*log(v(crossing)./g);
        remain = max(0,dt-tx);
        vs = alpha(crossing).*g;
        vnew(crossing) = vs+(g-vs).*exp(-remain./tauC(crossing));
    end
    vnew=max(vnew,0);
end

function Y = detectorTrace(vin,vinMid,dt,R,C,Rs,Vd)
    tc = (Rs.*R./(Rs+R)).*C;
    td = R.*C;
    alpha = R./(Rs+R);
    ed = exp(-dt./td);
    ec = exp(-dt./tc);
    Y = zeros(numel(vin),numel(R));
    Y(1,:) = alpha.*max(vin(1)-Vd,0);
    for k=1:numel(vinMid)
        Y(k+1,:) = detectorStep(Y(k,:),vinMid(k)-Vd,dt,tc,td,alpha,ed,ec);
    end
end
