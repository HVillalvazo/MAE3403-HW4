#region problem statement
'''
    (Problem 1) Create a Python program that simulates an industrial-scale gravel production process where crushed rocks
    are sieved through a pair of screens: the first screen is a large aperture screen that excludes rocks above a
    certain size and the second screen has a smaller aperture. The product is the fraction of rocks from between the screens.

    This version replaces:
        - Simpson integration (numericalMethods.py) with scipy.integrate.quad
        - Secant root-finding (numericalMethods.py) with scipy.optimize.fsolve

Assumptions:
    - Rocks are assumed to be spherical (even though real gravel is not).
    - Pre-sieved rock diameters follow a log-normal distribution where ln(D) ~ N(mu, sigma).
    - After sieving, the distribution is truncated between D_Min and D_Max.
    - 11 samples of N=100 rocks are drawn from the truncated distribution.
    - D units are in inches.
'''
#endregion

#region imports
import math
from random import random as rnd
from scipy.integrate import quad
from scipy.optimize import fsolve
#endregion

#region functions
def ln_PDF(D, mu, sig):
    """
    Computes f(D) for the log-normal probability density function.
    :param D: rock diameter
    :param mu: mean of ln(D)
    :param sig: standard deviation of ln(D)
    :return: f(D)
    """
    if D <= 0.0:
        return 0.0
    p = 1.0 / (D * sig * math.sqrt(2 * math.pi))
    _exp = -((math.log(D) - mu) ** 2) / (2 * sig ** 2)
    return p * math.exp(_exp)

def F_lnpdf(D, mu, sig):
    """
    Computes the CDF of the log-normal distribution from 0 to D using scipy.integrate.quad.
    :param D: upper integration limit
    :param mu: mean of ln(D)
    :param sig: standard deviation of ln(D)
    :return: probability F(D)
    """
    if D <= 0.0:
        return 0.0
    result, _ = quad(ln_PDF, 0, D, args=(mu, sig))
    return result

def F_tlnpdf(D, mu, sig, D_Min, D_Max, F_DMin, F_DMax):
    """
    Computes the CDF of the truncated log-normal distribution from D_Min to D.
    :param D: upper integration limit
    :param mu: mean of ln(D)
    :param sig: standard deviation of ln(D)
    :param D_Min: minimum diameter (small screen aperture)
    :param D_Max: maximum diameter (large screen aperture)
    :param F_DMin: CDF value at D_Min
    :param F_DMax: CDF value at D_Max
    :return: probability P(D_Min <= X <= D)
    """
    if D <= D_Min:
        return 0.0
    if D >= D_Max:
        return 1.0
    result, _ = quad(ln_PDF, D_Min, D, args=(mu, sig))
    return result / (F_DMax - F_DMin)

def makeSample(mu, sig, D_Min, D_Max, F_DMin, F_DMax, N=100):
    """
    Generates a random sample of N rock diameters drawn from the truncated log-normal distribution.
    Uses scipy.optimize.fsolve to invert the truncated CDF for each random probability.
    :param mu: mean of ln(D)
    :param sig: standard deviation of ln(D)
    :param D_Min: minimum diameter
    :param D_Max: maximum diameter
    :param F_DMin: CDF of ln_PDF at D_Min
    :param F_DMax: CDF of ln_PDF at D_Max
    :param N: sample size
    :return: list of N rock diameters
    """
    probs = [rnd() for _ in range(N)]
    # Use fsolve to find D such that F_tlnpdf(D) - p = 0 for each random probability p
    d_s = [fsolve(lambda D: F_tlnpdf(D[0], mu, sig, D_Min, D_Max, F_DMin, F_DMax) - p,
                  x0=[(D_Min + D_Max) / 2])[0] for p in probs]
    return d_s

def sampleStats(D, doPrint=False):
    """
    Computes the sample mean and variance of values in D.
    :param D: list of values
    :param doPrint: if True, prints mean and variance
    :return: (mean, variance)
    """
    N = len(D)
    mean = sum(D) / N
    var = sum((d - mean) ** 2 for d in D) / (N - 1)
    if doPrint:
        print(f"  mean = {mean:.4f} in,  var = {var:.6f} in²")
    return (mean, var)

def getPreSievedParameters(mean_ln, sig_ln):
    """
    Prompts the user for mu and sigma of the pre-sieved log-normal distribution.
    :param mean_ln: default mean of ln(D)
    :param sig_ln: default standard deviation of ln(D)
    :return: (mean_ln, sig_ln)
    """
    st = input(f'Mean of ln(D) for pre-sieved rocks? (ln({math.exp(mean_ln):.2f})={mean_ln:.4f}): ').strip()
    mean_ln = mean_ln if st == '' else float(st)
    st = input(f'Standard deviation of ln(D)? ({sig_ln:.4f}): ').strip()
    sig_ln = sig_ln if st == '' else float(st)
    return mean_ln, sig_ln

def getSieveParameters(D_Min, D_Max):
    """
    Prompts the user for the sieve aperture sizes.
    :param D_Min: default minimum diameter (small aperture)
    :param D_Max: default maximum diameter (large aperture)
    :return: (D_Min, D_Max)
    """
    st = input(f'Large aperture size (D_Max)? ({D_Max:.4f} in): ').strip()
    D_Max = D_Max if st == '' else float(st)
    st = input(f'Small aperture size (D_Min)? ({D_Min:.4f} in): ').strip()
    D_Min = D_Min if st == '' else float(st)
    return D_Min, D_Max

def getSampleParameters(N_samples, N_sampleSize):
    """
    Prompts the user for sampling parameters.
    :param N_samples: default number of samples
    :param N_sampleSize: default sample size
    :return: (N_samples, N_sampleSize)
    """
    st = input(f'How many samples? ({N_samples}): ').strip()
    N_samples = N_samples if st == '' else int(st)
    st = input(f'How many rocks per sample? ({N_sampleSize}): ').strip()
    N_sampleSize = N_sampleSize if st == '' else int(st)
    return N_samples, N_sampleSize

def makeSamples(mu, sig, D_Min, D_Max, F_DMin, F_DMax, N_sampleSize, N_samples, doPrint=True):
    """
    Generates N_samples samples of rock diameters and computes statistics for each.
    :param mu: mean of ln(D)
    :param sig: standard deviation of ln(D)
    :param D_Min: minimum diameter
    :param D_Max: maximum diameter
    :param F_DMin: CDF at D_Min
    :param F_DMax: CDF at D_Max
    :param N_sampleSize: number of rocks per sample
    :param N_samples: number of samples
    :param doPrint: print each sample's stats if True
    :return: (Samples, Means) — list of samples and list of sample means
    """
    Samples = []
    Means = []
    for n in range(N_samples):
        sample = makeSample(mu, sig, D_Min, D_Max, F_DMin, F_DMax, N=N_sampleSize)
        Samples.append(sample)
        stats = sampleStats(sample)
        Means.append(stats[0])
        if doPrint:
            print(f"Sample {n+1:02d}:  mean = {stats[0]:.4f} in,  var = {stats[1]:.6f} in²")
    return Samples, Means

def main():
    """
    Main driver for the gravel sieving simulation.
    Assumptions:
        - Rocks are spherical.
        - Pre-sieved rock diameters follow a log-normal distribution ln(D) ~ N(mu, sigma).
        - Post-sieving distribution is truncated to [D_Min, D_Max].
        - Default values: mu = ln(2), sigma = 1.0, D_Max = 1.0 in, D_Min = 3/8 in, 11 samples of 100 rocks each.

    Steps:
        1. Prompt user for mu, sigma, D_Max, D_Min, N_samples, N_sampleSize.
        2. Compute F_DMin and F_DMax using scipy.integrate.quad.
        3. For each sample, draw N random probabilities and invert the truncated CDF using scipy.optimize.fsolve.
        4. Compute and print sample mean and variance.
        5. Compute and print mean and variance of the sampling means.
    :return: None
    """
    # Default values
    mean_ln = math.log(2)   # mu = ln(2 inches)
    sig_ln = 1.0
    D_Max = 1.0             # large aperture in inches
    D_Min = 3.0 / 8.0       # small aperture in inches
    N_samples = 11
    N_sampleSize = 100
    go_again = True

    while go_again:
        # Step 1: get user inputs
        mean_ln, sig_ln = getPreSievedParameters(mean_ln, sig_ln)
        D_Min, D_Max = getSieveParameters(D_Min, D_Max)
        N_samples, N_sampleSize = getSampleParameters(N_samples, N_sampleSize)

        # Step 2: compute CDF boundaries using scipy quad
        F_DMin = F_lnpdf(D_Min, mean_ln, sig_ln)
        F_DMax = F_lnpdf(D_Max, mean_ln, sig_ln)
        print(f"\nF(D_Min={D_Min:.4f}) = {F_DMin:.6f},  F(D_Max={D_Max:.4f}) = {F_DMax:.6f}")
        print(f"Fraction of pre-sieved material captured: {(F_DMax - F_DMin)*100:.2f}%\n")

        # Steps 3 & 4: generate samples and print stats
        Samples, Means = makeSamples(mean_ln, sig_ln, D_Min, D_Max, F_DMin, F_DMax,
                                     N_sampleSize, N_samples, doPrint=True)

        # Step 5: stats of the sampling means
        mean_of_means, var_of_means = sampleStats(Means)
        print(f"\n--- Sampling Mean Statistics ---")
        print(f"Mean of the sampling means:      {mean_of_means:.4f} in")
        print(f"Variance of the sampling means:  {var_of_means:.6f} in²\n")

        ans = input('Go again? (y/N): ').strip().lower()
        go_again = 'y' in ans

#endregion

if __name__ == '__main__':
    main()