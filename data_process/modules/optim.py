import torch
import numpy as np
from tqdm import tqdm
from sklearn.cross_decomposition import CCA


class DummyTQDM():
    def __init__(self, array_like=[]):
        self.array_like = array_like
        
    def set_description_str(self, *args, **kwargs):
        pass
    def set_postfix_str(self, *args, **kwargs):
        pass
        
    def __iter__(self,):
        return  self.array_like.__iter__()

class NullContextManager_TQDM(object):
    def __init__(self, dummy_resource=None):
        self.dummy_resource = DummyTQDM(dummy_resource)
    def __enter__(self):
        return self.dummy_resource
    def __exit__(self, *args):
        pass
    


def optim_w_cca(Y, s, eps=1e-06, verbose=0):
    Y, s = np.asarray(Y), np.asarray(s)
    
    cca = CCA(1, tol=eps)
    cca.fit(Y, s)
    w = cca.x_rotations_
    corr = np.corrcoef(np.concatenate([Y @ w, s], 1).T)[0, 1]
    if verbose > 0:
        print(f"Optim w -> : from CCA,  corr: {corr.item():.4f}")
    return w





def optim_w(Y, s, w_init=None, lr=0.1, wd=1e-4,  max_iter=100, eps=1e-6, prob=False, init_as_mean=True,
            dtype=torch.float64, loss_plt=[], corr_plt=[], verbose=0 ):
    
    
    
    
    Y, s = torch.as_tensor(Y, dtype=dtype), torch.as_tensor(s, dtype=dtype)
    sz1, sz2 = Y.shape
    if w_init is None:
        if init_as_mean:
            w_weights = torch.ones(sz2, 1)/sz2
        else:
            w_weights = torch.randn(sz2, 1)
    else:
        w_weights = torch.as_tensor(w_init)
        
    w_weights = w_weights.type(dtype)
    w_weights.requires_grad_(True)
    opt = torch.optim.Adam([w_weights], lr=lr, weight_decay=wd)
    
    fun = lambda x: x
    if prob:
        fun = lambda x: torch.nn.functional.softmax(x, 0)

    loss_last = torch.inf
    d_postfix = ''
    
    tqdm_like = NullContextManager_TQDM
    if verbose > 0:
        tqdm_like = tqdm
    with tqdm_like(range(max_iter)) as t:
        
        t.set_description_str("Optim w -> ")
        for epoch in t:
            w = fun(w_weights)
            corr = torch.corrcoef(torch.concat([Y @ w, s], 1).T)[0, 1]
            # loss = 1- corr**2
            loss =  1 - torch.abs(corr)
            postfix = f" epoch {epoch}, cor: {corr.item():.4f}, loss: {loss.item(): .4f}"
            t.set_postfix_str(postfix)
            loss_plt += [loss.item()]
            corr_plt += [corr.item()]
            
            opt.zero_grad()
            loss.backward()
            opt.step()
            
            if torch.abs(loss_last - loss.detach()) < eps:
                d_postfix =  f" | early stop!"
                break
            loss_last = loss.detach()
            
        with torch.no_grad():
            corr = torch.corrcoef(torch.concat([Y @ w, s], 1).T)[0, 1]
            loss = 1- corr**2
            postfix = f" epoch {epoch}, cor: {corr.item():.4f}, loss: {loss.item(): .4f}{d_postfix}"
            t.set_postfix_str(postfix)

            
    return w.detach().cpu().numpy()



def optim_u(Y, S, u_init=None, lr=0.1, wd = 1e-4,  max_iter=100, eps=1e-6, prob=False, init_as_mean=True,
            restrict_fun = None, optimizer_type=None, 
            dtype=torch.float64, loss_plt=[], corr_plt=[], verbose=0):
    Y, S = torch.as_tensor(Y, dtype=dtype), torch.as_tensor(S, dtype=dtype)
    sz1, sz2 = Y.shape
    if u_init is None:
        if init_as_mean:
            u_weights = torch.ones(sz2, 1)/sz2
        else:
            u_weights = torch.randn(sz2, 1)
    else:
        u_weights = torch.as_tensor(u_init.copy())  
    u_weights = u_weights.type(dtype)
    u_weights.requires_grad_(True)
    
    if optimizer_type is None:
        opt = torch.optim.Adam([u_weights], lr=lr, weight_decay=wd)
    else:
        opt = optimizer_type([u_weights], lr=lr, weight_decay=wd)
    
    
    if restrict_fun is None:
        fun = lambda x: x
        if prob:
            fun = lambda x: torch.nn.functional.softmax(x, 0)
    else:
        fun = restrict_fun

    loss_last = torch.inf
    d_postfix=''
    
    tqdm_like = NullContextManager_TQDM
    if verbose > 0:
        tqdm_like = tqdm
    with tqdm_like(range(max_iter)) as t:
        t.set_description_str("Optim u -> ")
        for epoch in t:
            u = fun(u_weights)
            corr = torch.corrcoef(torch.concat([Y @ u, S @ u], 1).T)[0, 1]
            # loss = 1- corr**2
            loss =  1 - torch.abs(corr)
            postfix = f" epoch {epoch}, cor: {corr.item():.4f}, loss: {loss.item(): .4f}"
            t.set_postfix_str(postfix)
            loss_plt += [loss.item()]
            corr_plt += [corr.item()]
            
            opt.zero_grad()
            loss.backward()
            opt.step()
            
            if torch.abs(loss_last - loss.detach()) < eps:
                d_postfix = f" | early stop!"
                break
            loss_last = loss.detach()
            
        with torch.no_grad():
            corr = torch.corrcoef(torch.concat([Y @ u, S @ u], 1).T)[0, 1]
            loss = 1- corr**2
            postfix = f" epoch {epoch}, cor: {corr.item():.4f}, loss: {loss.item(): .4f}{d_postfix}"
            
    return u.detach().cpu().numpy()
        
def optimize_u_v(Y_t, S, max_iters=100, n_show=10, verbose=0, eps=1e-6):

    n_show = n_show if not verbose else 1
    p_dim, f_dim = 1, 2
    # init u by the mean value
    u_init = np.ones([Y_t.shape[p_dim], 1])/ Y_t.shape[p_dim] 
    u, w = u_init, None
    last_corr = -np.inf
    for iter in range(max_iters):
        # update w
        Y_sf = np.tensordot(Y_t, u, [p_dim, 0] ).squeeze()
        s = np.expand_dims(np.tensordot(S, u, [p_dim, 0]).squeeze(), -1)
        w = optim_w(Y_sf, s, w_init=w,  prob=False, verbose=verbose)
        
        # update u
        Y_sp = np.tensordot(Y_t, w, [f_dim, 0]).squeeze()
        u = optim_u(Y_sp, S, prob=True, verbose=verbose, u_init=u)
        
        # calculate corr
        y =  np.tensordot(Y_sp, u, [p_dim, 0])
        s = np.tensordot(S, u, [p_dim, 0] )
        corr = np.corrcoef(np.concatenate([y, s], 1).T)[0, 1]
        
        
        if (iter % n_show) == 0:
            print(f"iter: {iter}, corr: {corr: .4f}",)
            print() if verbose else None
            
        if np.abs(corr - last_corr) < eps:
            print(f"iter: {iter}, corr: {corr: .4f} | early stop",)
            print() if verbose else None
            break
    print(f"iter: {iter}, corr: {corr: .4f}",)
    return u, w
    