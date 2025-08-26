import numpy as np
# import matplotlib.pyplot as plt
import audit.accounting as act
import audit.audit_func as af
# import scipy.stats as stats
import torch

Device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")



class hyperparam_privacy(act.sgm):
    def __init__(self, q = 1, steps = 1, k_distribution = None):
        super().__init__(q, steps)
        self.k_distribution = k_distribution

    def std_from_eps_delta(self, epsilon, delta, sigma_min = 1e-4, sigma_max = 100.0, verbose = True):
        return super().std_from_eps_delta(epsilon, delta, sigma_min, sigma_max, verbose, id = self.k_distribution.distribtution_idtfier())
        
        
    def base_rdp_to_hyper_rdp(self, base_alg_rdp):
        if self.k_distribution.name == 'TNB':
            '''truncated negative bionomial distribution'''
            eta = self.k_distribution.eta
            gamma = self.k_distribution.gamma
            EK = self.k_distribution.EK

            '''2D optimization'''
            rdp_1 = base_alg_rdp.reshape(-1, 1)
            rdp_2 = base_alg_rdp.reshape(1, -1)

            alphas_1 = self.orders.reshape(-1, 1)
            alphas_2 = self.orders.reshape(1, -1)

            total_rdp = ( rdp_1 + (1 + eta) * (1 - 1 / alphas_2) * rdp_2 
                + (1 + eta) * np.log(1 / gamma) / alphas_2 
                + np.log(EK) / (alphas_1 - 1)
            )

            opt_rdp = np.min(total_rdp, axis = 1)
            # opt_rdp = np.diag(total_rdp)
            return opt_rdp
        
        else:
            raise NotImplementedError
        
    def rdp_from_std(self, std):
        base_alg_rdp = super().rdp_from_std(std)
        return self.base_rdp_to_hyper_rdp(base_alg_rdp)
    

class hyperparam_privacy_f_dp(hyperparam_privacy):
    def base_rdp_to_hyper_rdp(self, base_alg_rdp):
        raise Exception('should not call it')
    
    def rdp_from_std(self, std):
        raise Exception('should not call it')
    
    def eps_from_std(self, std, delta, mode = 'G'):
        if mode == 'G':
            GDP_mu = af.GDP_mu(self.steps, self.q, std)
        elif mode == 'S':
            std = (std**2 + (1 - self.q) * self.q)**0.5 / (self.q**2 * self.steps)**0.5
            GDP_mu = 1 / std
        else:
            raise NotImplementedError
        
        # print(f'GDP_mu: {GDP_mu}, 1 / GDP_mu: {1 / GDP_mu}')
        
        base_delta_should_be = delta / self.k_distribution.EK
        base_eps_should_be = af.GDP_eps_from_std(1 / GDP_mu, base_delta_should_be)

        '''minimize phi_d1(x * e^eps + delta) / phi_d1(x) for x \in [0, (1 - delta)/e^eps] by binary search'''
        phi_d1 = self.k_distribution.phi_d1

        FP = torch.linspace(1e-5, 1 - 1e-5, 1000, device=Device)
        FN = af.GDP_FN_from_FP(FP, GDP_mu)

        de = phi_d1(1 - FP).reshape(-1)
        no = phi_d1(FN).reshape(-1)

        '''get the max'''
        max_ratio, idx = torch.max(de / no, 0)

        '''second try of improved method'''
        target_delta_should_be = delta / self.k_distribution.EK
        def delta_h_from_eps_h(eps_h, max_ratio, GDP_mu):

            P_INT = int(1e7)
            low = eps_h
            high = eps_h * 20
            
            z_points = torch.linspace(low, high, P_INT, device=Device)
            int_length = (high - low) / P_INT

            '''integral part'''
            eps_points = torch.exp(eps_h - z_points)

            x_points_1 = -z_points / GDP_mu + GDP_mu / 2
            x_points_2 = -(z_points - torch.log(max_ratio)) / GDP_mu + GDP_mu / 2

            # int_inside_int = af.S.cdf(x_points_2) - af.S.cdf(x_points_1)

            def log_normal_cdf(x):
                return torch.log(torch.special.erfc(-x / torch.sqrt(torch.tensor(2.0)))) - torch.log(torch.tensor(2.0))

            log_cdf1 = log_normal_cdf(x_points_1)
            log_cdf2 = log_normal_cdf(x_points_2)
            # logdiffexp: log(exp(a) - exp(b)) = a + log(1 - exp(b - a)), assuming a > b
            def logdiffexp(a, b):
                return a + torch.log1p(-torch.exp(b - a))
            # Ensure log_cdf2 > log_cdf1 for stability
            mask = log_cdf2 > log_cdf1
            int_inside_int = torch.zeros_like(log_cdf1)
            int_inside_int[mask] = torch.exp(logdiffexp(log_cdf2[mask], log_cdf1[mask]))
            int_inside_int[~mask] = 0.0

            int_result = (int_inside_int * eps_points * int_length).sum()

            '''more accurate'''
            a = af.delta_from_eps(eps_h, GDP_mu)
            b = int_result

            return a + b
        
        IT_NUM = 20
        eps_h_low = base_eps_should_be
        eps_h_high = base_eps_should_be * 10
        while IT_NUM > 0:
            eps_h = (eps_h_low + eps_h_high) / 2
            computed_delta_h = delta_h_from_eps_h(eps_h, max_ratio, GDP_mu)
            if computed_delta_h < target_delta_should_be:
                '''eps_h too high'''
                eps_h_high = eps_h
            else:
                '''eps_h too low'''
                eps_h_low = eps_h
            IT_NUM -= 1

        return float(eps_h), None
    
class K_distribution:
    def __init__(self, k_infi, *args, **kwargs):
        assert k_infi >= 2
        self.k_infi = k_infi
        self.prob_list = []
        self.validated = False

    def init_probs(self):
        raise NotImplementedError
    
    def validate(self):
        assert len(self.prob_list) > 0
        assert sum(self.prob_list) <= 1, f'prob sum: {sum(self.prob_list)}, > 1, check the distritbuion'
        assert sum(self.prob_list) >= 1 - 1e-7, f'prob sum: {sum(self.prob_list)}, too small, should increase k_infi'
        self.validated = True

    def sample(self, size = 1):
        if not self.validated:
            raise ValueError('distribution not validated')
        # self.prob_list.append(1 - sum(self.prob_list) )
        return np.random.choice(list(range(len(self.prob_list))), p = self.prob_list, size = size)

    def phi_d1(self, x):
        '''probability generating function's first derivative'''
        x = x.reshape(-1, 1).to(self.Ks_tensor.device)

        Ks_tensor = self.Ks_tensor[1:]
        probs_tensor = self.probs_tensor[1:]

        Ks_tensor = self.Ks_tensor.reshape(1, -1)
        probs_tensor = self.probs_tensor.reshape(1, -1)

        polynomial = x ** (Ks_tensor - 1) * Ks_tensor
        return (probs_tensor * polynomial ).sum(dim = 1)
        

class truncated_negative_binomial(K_distribution):
    def __init__(self, k_infi, eta, gamma):
        super().__init__(k_infi)
        self.eta = eta
        self.gamma = gamma
        self.name = 'TNB'
        
        self.init_probs()
        self.validate()

    def distribtution_idtfier(self):
        return f'{self.name}_eta_{self.eta}_gamma_{self.gamma}'

    def init_probs(self):
        assert self.eta > -1
        assert self.gamma > 0 and self.gamma < 1

        self.prob_list = [0]
        if self.eta == 0:
            for k in range(1, self.k_infi):
                self.prob_list.append(
                    (1 - self.gamma)**k / k / np.log(1 / self.gamma)
                )
            self.EK = (1 / self.gamma - 1) / np.log(1 / self.gamma)
        else:
            self.prob_list.append(
                    (1 - self.gamma) / (self.gamma**(-self.eta) - 1) * self.eta
                )
            
            for k in range(2, self.k_infi):
                self.prob_list.append(
                     self.prob_list[-1] * (1 - self.gamma) * (k - 1 + self.eta) / k
                )

            self.EK = self.eta * (1 - self.gamma) / self.gamma / (1 - self.gamma**self.eta)

        print(f'distribution expectation: E[K]: {self.EK}\n')
        self.probs_tensor = torch.tensor(self.prob_list, device=Device)
        self.Ks_tensor = torch.arange(0, len(self.prob_list), device=Device)


class simple_distribution(K_distribution):
    def __init__(self, k_infi, k, prob):
        super().__init__(k_infi)
        self.k = k
        self.prob = prob
        
        self.init_probs()
        self.validate()

    def distribtution_idtfier(self):
        return f'simple_k_{self.k}_prob_{self.prob}'

    def init_probs(self):
        assert self.k > 1
        assert self.prob >= 0 

        self.prob_list = [0]
        self.prob_list.append(1 - self.prob)
        for i in range(2, self.k):
            self.prob_list.append(0)
        self.prob_list.append(self.prob)
        self.EK = self.k * self.prob + 1 - self.prob

        print(f'distribution expectation: E[K]: {self.EK}\n')
        self.probs_tensor = torch.tensor(self.prob_list, device=Device)
        self.Ks_tensor = torch.arange(0, len(self.prob_list), device=Device)


