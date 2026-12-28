import math

def pass_at_k(tries, correct, k):
    # tries: how many answers the model wrote
    # correct: how many of them are right
    # k: how many different answers you pick at random
    # return the chance at least one of your k is right

    if k<=0 :
        return 0.0
    if tries <= 0 or correct <= 0 : 
        return 0.0
    wrong = tries - correct
    if(wrong < k) :
        return 1.0
    
    return 1.0 - (math.comb(wrong , k) / math.comb(tries , k))
    pass
