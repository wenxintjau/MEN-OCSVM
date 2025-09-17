function Out = menocsvm(X, Xu, opts, nu, delta, tau, t, beta)
    % Manifold Elastic Net One-Class SVM
    % Inputs:
    %   X       - n x p matrix, labeled positive samples
    %   Xu      - m x p matrix, unlabeled samples
    %   opts    - struct, hyperparameters (lam1, lam2, lam4, L0, jl1, accel)
    %   nu      - parameter for loss function
    %   delta   - smoothing parameter for huberized hinge loss
    %   tau     - parameter for loss function
    %   t       - parameter for extrapolation
    %   beta    - parameter for extrapolation
    % Outputs:
    %   Out     - struct, results (rho, w, L, iter, hist_obj, hist_err, time)

    % Combine labeled and unlabeled data for manifold regularization
    Xm = [X; Xu];
    [n, p] = size(X);

    % Initialize parameters
    maxit = 200;
    tol = 1e-4;
    rho0 = 0;
    w0 = zeros(p, 1);
    accel = 1;  % Default: use extrapolation
    fix_rho = 0;

    % Extract hyperparameters from opts
    if isfield(opts, 'lam1');  lam1 = opts.lam1;  end
    if isfield(opts, 'lam2');  lam2 = opts.lam2;  end
    if isfield(opts, 'lam4');  lam4 = opts.lam4;  end
    if isfield(opts, 'L0');    L0 = opts.L0;      end
    if isfield(opts, 'jl1');   jl1 = opts.jl1;    end

    % Configure graph Laplacian parameters
    options.NN = jl1;
    options.GraphDistanceFunction = 'cosine';
    options.GraphWeightParam = '0';
    options.LaplacianNormalize = '0';
    options.LaplacianDegree = '2';
    options.GraphWeights = 'binary';  % Binary weights for acceleration

    % Compute graph Laplacian and convert to sparse matrix
    La = laplacian(options, Xm);
    La = sparse(La);

    % Initialize extrapolation variables
    nstall1 = 0;
    nstall2 = 0;
    rho_hat = rho0;
    w_hat = w0;

    % Define huberized hinge loss function (F1) and its gradient (gradF1)
    F1 = @(u) (u < -delta).*(-u - delta/2) + ...
              (u >= -delta & u < 0).*(u.^2/(2*delta)) + ...
              (u >= 0 & u < delta).*(tau*u.^2/(2*delta)) + ...
              (u >= delta).*(tau*(u - delta/2));
    
    gradF1 = @(u) (u < -delta).*(-1) + ...
                  (u >= -delta & u < 0).*(u/delta) + ...
                  (u >= 0 & u < delta).*(tau*u/delta) + ...
                  (u >= delta).*(tau);

    % Define manifold regularization term (F2)
    F2 = @(w) w' * Xm' * La * Xm * w;

    % Calculate Lipschitz constant upper bound
    L_max = norm(X, 'fro')^2/(n*nu*delta) + 2*norm(full(Xm'*La*Xm), 2);
    if isempty(opts.L0)
        L_max = min(L_max, 1000);  % Limit L_max to avoid overflow
    end

    % Initialize Lipschitz constant L
    if isfield(opts, 'L0')
        L = opts.L0;
    else
        L_max1 = norm(X, 'fro')^2;
        L = 2*L_max1/(n*nu*delta) + 2*norm(Xm'*La*Xm, 2);
    end
    eta = 1.5;  % Factor to increase L during line search

    % Efficient computation for sparse solutions
    if nnz(w_hat) <= 0.5*p
        z_hat = X * sparse(w_hat) - rho_hat;
    else
        z_hat = X * w_hat - rho_hat;
    end

    % Compute initial objective (differentiable part) and gradient
    f_hat = sum(F1(z_hat)/(nu*n)) + lam4/(2*n^2)*F2(w_hat);
    grad_phi = ((gradF1(z_hat))' * X)';
    grad_f = zeros(p+1, 1);
    grad_f(1) = -1*ones(1, n)*gradF1(z_hat)/(nu*n);  % Gradient w.r.t rho
    grad_f(2:end) = grad_phi/(nu*n) + lam4/(n^2)*(Xm'*La*Xm*w_hat);  % Gradient w.r.t w

    % Initialize initial objective (full) and history arrays
    if nnz(w0) <= 0.5*p
        z0 = X * sparse(w0) - rho0;
    else
        z0 = X * w0 - rho0;
    end
    f01 = F1(z0);
    f0 = sum(f01/(nu*n)) + lam1*sum(abs(w0)) + lam2/2*sum(w0.^2) - rho0 + lam4/(2*n^2)*F2(w0);
    hist_obj = zeros(maxit, 1);
    hist_err = zeros(maxit, 2);
    time_vec = zeros(maxit+1, 1);

    % Main iteration loop
    for iter = 1:maxit
        tic;

        % Update rho (threshold)
        if ~fix_rho
            rho = (L*rho_hat - grad_f(1) + 1)/L;
        end

        % Update w (feature weights) with L1 regularization
        w_grad = L*w_hat - grad_f(2:end);
        w = sign(w_grad) .* max(0, abs(w_grad) - lam1)/(L + lam2);

        % Efficient computation for sparse w
        if nnz(w) <= 0.5*p
            z = X * sparse(w) - rho;
        else
            z = X * w - rho;
        end

        % Compute differentiable part of objective
        f1 = F1(z);
        f = sum(f1/(nu*n)) + lam4/(2*n^2)*F2(w);

        % Extrapolation (v^k in paper)
        rhoh = rho + beta*(rho - rho0);
        wh = w + beta*(w - w0);
        zh = z + beta*(z - z0);

        % Compute objective for extrapolated point
        fh = sum(F1(zh)/(nu*n)) + lam1*sum(abs(wh)) + lam2/2*sum(wh.^2) - rhoh + lam4/(2*n^2)*F2(wh);

        % Backtracking line search to adjust L
        while L < L_max && f > f_hat + grad_f(1)*(rho - rho_hat) + ...
                (w - w_hat)'*grad_f(2:end) + L/2*((rho - rho_hat)^2 + sum((w - w_hat).^2))
            
            L = min(eta*L, L_max);  % Increase L and re-update variables
            if ~fix_rho
                rho = (L*rho_hat - grad_f(1) + 1)/L;
            end
            w_grad = L*w_hat - grad_f(2:end);
            w = sign(w_grad) .* max(0, abs(w_grad) - lam1)/(L + lam2);
            
            % Recompute z for updated w
            if nnz(w) <= 0.5*p
                z = X * sparse(w) - rho;
            else
                z = X * w - rho;
            end
            f1 = F1(z);
            f = sum(f1/(nu*n)) + lam4/(2*n^2)*F2(w);
        end

        % Compute full objective and error history
        f = f + lam1*sum(abs(w)) + lam2/2*sum(w.^2) - rho;
        hist_obj(iter) = f;

        % Check convergence criteria
        if f < f0
            % Relative error of solution change
            relerr1 = sqrt((rho - rho0)^2 + sum((w - w0).^2)) / (1 + sqrt(rho0^2 + sum(w0.^2)));
            crit1 = relerr1 <= tol;
            nstall1 = crit1 ? nstall1 + 1 : 0;
            hist_err(iter, 1) = relerr1;

            % Relative error of objective change
            relerr2 = abs(f - f0)/(1 + f0);
            crit2 = relerr2 <= tol;
            nstall2 = crit2 ? nstall2 + 1 : 0;
            hist_err(iter, 2) = relerr2;
        end

        % Stop if converged (3 consecutive small errors)
        if nstall1 >= 3 && nstall2 >= 3
            break;
        end

        % Update extrapolation variables
        if f < fh
            rho_hat = rho;
            w_hat = w;
            z_hat = z;
            beta = t*beta;
        else
            rho_hat = rhoh;
            w_hat = wh;
            z_hat = zh;
            beta = min(beta/t, 1);
        end

        % Update initial points for next iteration
        rho0 = rho;
        w0 = w;
        z0 = z;

        % Recompute objective (differentiable part) and gradient
        f_hat = sum(F1(z_hat)/(nu*n)) + lam4/(2*n^2)*F2(w_hat);
        grad_phi = ((gradF1(z_hat))' * X)';
        grad_f(1) = -1*ones(1, n)*gradF1(z_hat)/(nu*n);
        grad_f(2:end) = grad_phi/(nu*n) + lam4/(n^2)*(Xm'*La*Xm*w_hat);

        % Record time
        time_vec(iter+1) = time_vec(iter) + toc;
    end

    % Prepare output structure
    Out.iter = iter;
    Out.hist_obj = hist_obj(1:iter);
    Out.hist_err = hist_err(1:iter, :);
    Out.rho = rho;
    Out.w = w;
    Out.L = L;
    Out.time = time_vec(1:min(maxit, iter)+1);
end