from residual import *
from scipy.sparse import csr_matrix
def test():
 rng=np.random.default_rng(550)
 n=192
 T=normalize(csr_matrix(rng.uniform(size=(n,120))**12))
 y=rng.standard_normal((n,76))/np.sqrt(n)
 y-=y.mean(0)
 R=(T@T.T).toarray()
 diag=R.diagonal().copy()
 np.fill_diagonal(R,0.)
 A=y@y.T-.33*R
 f,j,relative,values=basis(A)
 expected=np.linalg.eigvalsh(A)
 assert np.allclose(np.sort(abs(expected))[-64:],np.sort(abs(values)),atol=1.e-7)
 payload=residual_blob(.33,j,f)
 alpha,signs,decoded=read_blob(payload,n)
 assert np.array_equal(signs,j)
 b=rng.uniform(size=(33,n))
 got=apply_code(payload,T,diag,b)
 estimate=(decoded*signs)@decoded.T
 assert np.max(abs(got-b@(.33*R+estimate)))<1.e-9
 assert abs(sq(A-estimate)-error(sq(A),A@decoded,decoded,signs))<1.e-8
 print('Signed code round trip and matrix residual checks passed')
if __name__=='__main__':test()
