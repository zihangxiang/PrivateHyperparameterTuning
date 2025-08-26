import audit.hyperparam_privacy as hp
import audit.accounting as act

if __name__ == '__main__':
    q_b = 1 # tau in the paper
    steps = 1000 # N in the paper

    eta = 1 # eta parameter for TNB
    gamma = 1 * 1e-2 # gamma parameter for TNB
    K_distribution = hp.truncated_negative_binomial(
        k_infi = int(1e5), # store the first 100000 elements, shoule increase if error occurs
        eta = eta, 
        gamma = gamma
    )

    hppm = hp.hyperparam_privacy_f_dp(
        q = q_b,
        steps = steps,
        k_distribution = K_distribution,
    )

    base_epsilon = 4 # epsilon_B in the paper
    delta = 1e-5
    # base algorithm privacy mechanism
    sgm_privacy = act.sgm(  
        q = q_b,
        steps = steps,
    )
    # the std of gaussian noise to satify the base algorithm privacy level: (base_epsilon, delta)
    std, _ = sgm_privacy.std_from_eps_delta(base_epsilon, delta)
    print(f'==> std: {std}')

    # epsilon_U in the paper
    epsilon_after_hyperparameter_tuning, _ = hppm.eps_from_std(std, delta)
    print(f'==> epsilon_after_hyperparameter_tuning: {epsilon_after_hyperparameter_tuning}')