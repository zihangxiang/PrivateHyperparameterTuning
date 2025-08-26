import numpy as np
import scipy.stats
import math
import random
import torch
import time
import scipy.stats as stats
from scipy.stats import norm as scipy_norm
Device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
S = torch.distributions.normal.Normal(0, 1)

def get_privacy_spent(orders, rdp, delta):
    r"""Computes epsilon given a list of Renyi Differential Privacy (RDP) values at
    multiple RDP orders and target ``delta``.
    The computation of epslion, i.e. conversion from RDP to (eps, delta)-DP,
    is based on the theorem presented in the following work:
    Borja Balle et al. "Hypothesis testing interpretations and Renyi differential privacy."
    International Conference on Artificial Intelligence and Statistics. PMLR, 2020.
    Particullary, Theorem 21 in the arXiv version https://arxiv.org/abs/1905.09982.
    Args:
        orders: An array (or a scalar) of orders (alphas).
        rdp: A list (or a scalar) of RDP guarantees.
        delta: The target delta.
    Returns:
        Pair of epsilon and optimal order alpha.
    Raises:
        ValueError
            If the lengths of ``orders`` and ``rdp`` are not equal.
    """
    orders_vec = np.atleast_1d(orders)
    rdp_vec = np.atleast_1d(rdp)

    if len(orders_vec) != len(rdp_vec):
        raise ValueError(
            f"Input lists must have the same length.\n"
            f"\torders_vec = {orders_vec}\n"
            f"\trdp_vec = {rdp_vec}\n"
        )

    eps = (
        rdp_vec
        - (np.log(delta) + np.log(orders_vec)) / (orders_vec - 1)
        + np.log((orders_vec - 1) / orders_vec)
    )

    # special case when there is no privacy
    if np.isnan(eps).all():
        return np.inf, np.nan

    idx_opt = np.nanargmin(eps)  # Ignore NaNs
    # print(f'best alpha: {orders_vec[idx_opt]}')

    return eps[idx_opt], orders_vec[idx_opt], idx_opt

def clopper_pearson(x, n, cfd_level=0.05):
    r"""Estimate the confidence interval for a sampled Bernoulli random
        variable.
        `x` is the number of successes and `n` is the number trials (x <=
        n). `alpha` is the confidence level (i.e., the true probability is
        inside the confidence interval with probability 1-alpha). The
        function returns a `(low, high)` pair of numbers indicating the
        interval on the probability.
        """
    beta_ppf = scipy.stats.beta.ppf

    # lo = b(alpha / 2, x, n - x + 1)
    # hi = b(1 - alpha / 2, x + 1, n - x)
    # return 0.0 if math.isnan(lo) else lo, 1.0 if math.isnan(hi) else hi

    lo = beta_ppf(cfd_level / 100, x, n - x + 1)
    hi = beta_ppf(1 - cfd_level, x + 1, n - x)
    return 0.0 if math.isnan(lo) else lo, 1.0 if math.isnan(hi) else hi


    

def rate_to_privacy_lower_region(false_positive, false_negative, delta, *args, **kwargs):
    """Converts false positive and false negative rates to privacy.

    Args:
        false_positive: The false positive rate.
        false_negative: The false negative rate.

    Returns:
        The privacy value (epsilon).
    """
    # try:
    #     c_1 = np.log((1 - false_positive - delta) / false_negative)
    a = (1 - false_positive - delta) / false_negative
    b = (1 - false_negative - delta) / false_positive

    if a > 0 and b > 0:
        return max(np.log(a), np.log(b), 0)
    elif a > 0:
        return max(np.log(a), 0)
    elif b > 0:
        return max(np.log(b), 0)
    else:
        return 0
    
def rate_to_privacy_higher_region(false_positive, false_negative, delta, *args, **kwargs):
    """Converts false positive and false negative rates to privacy.

    Args:
        false_positive: The false positive rate.
        false_negative: The false negative rate.

    Returns:
        The privacy value (epsilon).
    """
    # try:
    #     c_1 = np.log((1 - false_positive - delta) / false_negative)
    a = (false_positive - delta) / (1 - false_negative)
    b = (false_negative - delta) / (1 - false_positive)

    if a > 0 and b > 0:
        return max(np.log(a), np.log(b), 0)
    elif a > 0:
        return max(np.log(a), 0)
    elif b > 0:
        return max(np.log(b), 0)
    else:
        return 0

        
def rate_to_privacy_region(
        false_positive_high, false_negative_high,
        false_positive_low, false_negative_low,
        delta, *args, **kwargs
):
    # if false_positive_low <= 1 - false_negative_high :
    #     eps = rate_to_privacy_lower_region(false_positive_high, false_negative_high, delta)
    eps_1 = rate_to_privacy_higher_region(false_positive_low, false_negative_low, delta)
    eps_2 = rate_to_privacy_lower_region(false_positive_high, false_negative_high, delta)

    
    return max(eps_1, eps_2)


def rate_to_privacy_primary(false_positive, false_negative, delta, *args, **kwargs):
    """Converts false positive and false negative rates to privacy.

    Args:
        false_positive: The false positive rate.
        false_negative: The false negative rate.

    Returns:
        The privacy value (epsilon).
    """
    # try:
    #     c_1 = np.log((1 - false_positive - delta) / false_negative)
    a = (1 - false_positive - delta) / false_negative
    b = (1 - false_negative - delta) / false_positive

    if a > 0 and b > 0:
        return max(np.log(a), np.log(b), 0)
    elif a > 0:
        return max(np.log(a), 0)
    elif b > 0:
        return max(np.log(b), 0)
    else:
        return 0



def rate_to_privacy_renyi(
    false_positive_high, false_negative_high,
    false_positive_low, false_negative_low,
    delta, alpha,
    *args, **kwargs,
):
    # assert fp + fn <= 1, f'fp: {fp}, fn: {fn}, delta: {delta}, alpha: {alpha}, fp + fn: {fp + fn}'
    def safe_rdp_compute(x, y):
        ''' return log( x**alpha * (1 - y)**(1 - alpha) + (1 - x)**alpha * y**(1 - alpha) ) / (alpha - 1) safely'''
        if x == 1:
            return ( alpha * np.log(x) + (1 - alpha) * np.log(1 - y) ) / (alpha - 1)
        elif x == 0:
            return ( alpha * np.log(1 - x) + (1 - alpha) * np.log(y) ) / (alpha - 1)
        

        if y == 1:
            return ( alpha * np.log(1 - x) + (1 - alpha) * np.log(y) ) / (alpha - 1)
        elif y == 0:
            return ( alpha * np.log(x) + (1 - alpha) * np.log(1 - y) ) / (alpha - 1)

        # if y > 0.5:
        #     return ( alpha * np.log(x) + (1 - alpha) * np.log(1 - y) ) / (alpha - 1)
        # else:
        #     return ( alpha * np.log(1 - x) + (1 - alpha) * np.log(y) ) / (alpha - 1)
        '''safe compute'''
        t_1 = x * (1 - y)**(1 / alpha) / (1 - y)
        t_2 = (1 - x) * y**(1 / alpha) / y

        max_t = max(t_1, t_2)

        new_t_1 = t_1 / max_t
        new_t_2 = t_2 / max_t

        return (np.log(new_t_1**alpha + new_t_2**alpha) + alpha * np.log(max_t)) / (alpha - 1)

    # print(f'==> fp: {fp}, fn: {fn}, delta: {delta}, alpha: {alpha}')

    rdp_candidate = []

    ''''''
    if false_positive_high <= 1 - false_negative_high :
        rdp_1 = safe_rdp_compute(false_positive_high, false_negative_high)
        rdp_2 = safe_rdp_compute(false_negative_high, false_positive_high)
        rdp_candidate.append( max(rdp_1, rdp_2) )
    else:
        if false_positive_low  <= 1 - false_negative_high:
            if false_positive_high  <= 1 - false_negative_low:
                ''''''
                rdp_1 = safe_rdp_compute(false_positive_low, false_negative_high)
                rdp_2 = safe_rdp_compute(false_negative_high, false_positive_low)
                r_tmp_1 =  min(rdp_1, rdp_2) 
                ''''''
                rdp_1 = safe_rdp_compute(false_negative_low, false_positive_high)
                rdp_2 = safe_rdp_compute(false_positive_high, false_negative_low)
                r_tmp_2 =  min(rdp_1, rdp_2)
                rdp_candidate.append( max(r_tmp_1, r_tmp_2) )
            else:
                rdp_candidate.append( 0 )

        else:
            if false_positive_high  <= 1 - false_negative_low:
                rdp_candidate.append( 0 )
            else:
                if false_positive_low  <= 1 - false_negative_low:
                    ''''''
                    rdp_1 = safe_rdp_compute(false_positive_low, false_negative_high)
                    rdp_2 = safe_rdp_compute(false_negative_high, false_positive_low)
                    r_tmp_1 =  min(rdp_1, rdp_2) 
                    ''''''
                    rdp_1 = safe_rdp_compute(false_negative_low, false_positive_high)
                    rdp_2 = safe_rdp_compute(false_positive_high, false_negative_low)
                    r_tmp_2 =  min(rdp_1, rdp_2)
                    rdp_candidate.append( max(r_tmp_1, r_tmp_2) )
                else:
                    rdp_1 = safe_rdp_compute(false_positive_low, false_negative_low)
                    rdp_2 = safe_rdp_compute(false_negative_low, false_positive_low)
                    rdp_candidate.append( max(rdp_1, rdp_2) )


    ''''''
    rdp = max(rdp_candidate)
    info = get_privacy_spent(alpha, rdp, delta)
    # print(f'==> alpha: {alpha}, rdp: {rdp}, info: {info}')
    # print(f'eps: {eps}, alphas: {alphas}, fp: {fp}, fn: {fn}')
    return info[0]








def rate_to_privacy_gdp(fp, fn, delta, alpha, *args, **kwargs):
    # cdf = scipy.stats.norm.cdf
    ppf = scipy.stats.norm.ppf  
    
    ''' gaussian dp and then transform'''
    ''' the inverse of normal distribution cdf is f, a = f(fp)'''
    mu_1 = max( ppf(1 - fp) - ppf(fn), 0)
    mu_2 = max( ppf(1 - fn) - ppf(fp), 0)
    mu_lower = max(mu_1, mu_2)
    if mu_lower == 0:
        return 0

    assert mu_lower > 0, f'fp: {fp}, fn: {fn}, delta: {delta}, alpha: {alpha}, mu_lower: {mu_lower}'
    return GDP_eps_from_std(1 / mu_lower, delta)



def fp_fn_summary(guess, truth, cfd_level = 0.05):
    s_time = time.time()
    assert guess.max() <= 1 and guess.min() >= 0
    assert truth.max() <= 1 and truth.min() >= 0

    tries = truth.reshape(-1).shape[0]
    # print(111, guess.shape, truth.shape)

    truth = truth.reshape(-1, 1)
    ''' positive and negative '''
    positives = torch.sum(truth)
    negatives = tries - positives

    '''true positive'''
    tp_vec = torch.sum(guess * truth, dim=0)

    '''true negative'''
    tn_vec = torch.sum((1 - guess) * (1 - truth), dim=0)

    rate_holder = []
    
    for tp, tn in zip(tp_vec, tn_vec):

        '''true positive rate'''
        tpr_result = tp / positives
        tpr_low, tpr_high = clopper_pearson(int(tpr_result * tries), tries, cfd_level=cfd_level)

        '''true negative rate'''
        tnr_result = tn / negatives
        tnr_low, tnr_high = clopper_pearson(int(tnr_result * tries), tries, cfd_level=cfd_level)

        '''false positive rate'''
        fpr_result = 1 - tnr_result
        fpr_low, fpr_high = clopper_pearson(int(fpr_result * tries), tries, cfd_level=cfd_level)

        '''false negative rate'''
        fnr_result = 1 - tpr_result
        fnr_low, fnr_high = clopper_pearson(int(fnr_result * tries), tries, cfd_level=cfd_level)

        acc = float((tp + tn) / tries)  
        rate_holder.append(
            {
            'low': {
                'fpr': fpr_low, 
                'fnr': fnr_low, 
                'tpr': tpr_low, 
                'tnr': tnr_low
                },
            'high': {
                'fpr': fpr_high, 
                'fnr': fnr_high, 
                'tpr': tpr_high, 
                'tnr': tnr_high
                },
            'acc': acc,
            'stats': {
                'ntp':  int(tp),
                'ntn':  int(tn),
                'nfp':  int(negatives - tn),
                'nfn':  int(positives - tp),
                'np':   int(positives),
                'nn':   int(negatives),
                },
            }
        ) 
    print(f'==> gussing result at different TH, time consumed: {time.time() - s_time:.4f}')
    return rate_holder  

def GDP_mu(T, q, base_std):

    c = q * np.sqrt(T)
    mu = np.sqrt(2) * c * np.sqrt(
                            np.exp(base_std**(-2)) * stats.norm.cdf(1.5 / base_std) +
                            3 * stats.norm.cdf(-0.5 / base_std) - 2
                            )
    return mu

def GDP_FN_from_FP(FP, mu):
    cdf = S.cdf
    ppf = S.icdf
    return cdf( ppf(1 - FP) - mu )


def delta_from_eps(eps, mu):
    # cdf = S.cdf
    # # ppf = S.icdf
    # # pdf = lambda x: S.log_prob(x).exp()
    # left = cdf(-eps / mu + mu / 2)
    # right = math.e**eps * cdf(-eps / mu - mu / 2)
    # computed_delta = left - right
    # return computed_delta

    log_cdf = scipy_norm.logcdf

    if isinstance(eps, torch.Tensor):
        eps_ = eps.cpu().numpy()
    else:
        eps_ = eps

    log_left = log_cdf(-eps_ / mu + mu / 2)
    log_right = log_cdf(-eps_ / mu - mu / 2) + eps_

    # print(f'eps: {eps}, log_left: {log_left}, log_right: {log_right}')
    computed_delta = np.exp(np.expm1(log_left - log_right) + log_right)
    return computed_delta

def std_from_eps_delta_GDP(eps, delta):
    mu_min, mu_max = 1 / 100, 1 / 0.5
    mu = (mu_min + mu_max) / 2

    ite_num = 0 
    while True:
        computed_delta = delta_from_eps(eps, mu)
        if computed_delta < delta:
            mu_min = mu
        else:
            mu_max = mu
        mu = (mu_min + mu_max) / 2

        # print(f'mu: {mu}, computed_delta: {computed_delta}, delta: {delta}')

        ite_num += 1
        if ite_num > 20:
            break

    return 1 / mu


def GDP_eps_from_std(std, delta):
    s_time = time.time()
    '''fixing from mu = 1, std = std to std = 1, mu = 1/std'''
    mu = 1 / std
    cdf = S.cdf
    ppf = S.icdf
    pdf = lambda x: S.log_prob(x).exp()

    '''method 1'''
    eps_min, eps_max = -1e2, 1e2
    eps = torch.tensor((eps_min + eps_max) / 2)

    ite_num = 0 
    while True:
        # computed_delta = cdf(-eps / mu + mu / 2) - math.e**eps * cdf(-eps / mu - mu / 2)
        computed_delta = delta_from_eps(eps, mu)
        
        if computed_delta < delta:
            eps_max = eps
        else:
            eps_min = eps
        eps = (eps_min + eps_max) / 2

        ite_num += 1
        if ite_num > 20:
            break


    return float(eps)


def laplace_dp_from_std_to_eps(std):

    mu = 1 / std
    cdf = scipy.stats.laplace.cdf
    ppf = scipy.stats.laplace.ppf  
    # ''''''

    alpha = np.linspace(1e-20, 1, int(1e6))
    beta = cdf( ppf(1 - alpha) - mu )
    make_figure(alpha, beta, 'laplace')

    eps_min, eps_max = 1e-4, 100
    eps = (eps_min + eps_max) / 2
    delta = 0
    while True:
        # print(111, eps)
        computed_delta = np.max(1 - beta - np.exp(eps) * alpha)
        print(f'eps: {eps}, computed_delta: {computed_delta}, delta: {delta}')
        if computed_delta < delta:
            eps_max = eps
        else:
            eps_min = eps
        eps = (eps_min + eps_max) / 2

        if abs(computed_delta - delta) / computed_delta < 1e-4:
            break
    return eps



def make_figure(alpha, beta, name):
    import matplotlib.pyplot as plt
    plt.figure()
    plt.plot(alpha, beta)
    plt.xlim(1e-9, 1)
    plt.ylim(1e-9, 1)
    # plt.xscale('log')
    # plt.yscale('log')
    '''make equal x-y scale'''
    plt.gca().set_aspect('equal', adjustable='box')
    plt.savefig(f'./{name}.png')


if __name__ == '__main__':

    '''fixed sensitivity = 1'''

    std = 1 / 1

    delta = 1e-5
    
    ''''''
    eps_gaussian_mech = (2 * np.log(1.25 / delta) * 1)**0.5 / std

    ''''''
    eps_gaussian_DP = GDP_eps_from_std( std, delta)

    ''''''
    DEFAULT_ALPHAS = [1 + x / 10.0 for x in range(1, 200)] + list(range(22, 64))
    orders = np.atleast_1d(DEFAULT_ALPHAS)
    eps_rdp = get_privacy_spent(orders, orders / 2 / std**2, delta)

    ''''''
    print(f'eps_gaussian_mech_classic: {eps_gaussian_mech}, eps_gaussian_DP: {eps_gaussian_DP}, eps_rdp: {eps_rdp}')