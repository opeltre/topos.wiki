# Fields and Domains 

In topos, index ranges are represented by instances of the `Domain` base class, 
which may be thought of as a type of admissible keys. 

The `Field` [functor](https://wikipedia.org/wiki/functor_(functional_programming))
then assigns to any domain $D$ to the tensor type `Field(D)` representing the algebra 
$\mathbb{R}^D$ of functions on $D$.

Internally, `Field(D)` instances simply hold a 1D-torch vector of length `D.size`. 
A field instance can be created from any numerical data of the appropriate size, 
by calling `x = Field(D)(data)` or the equivalent form `x = D.field(data)`.
Domains also provide common constructors such as `D.zeros(), D.ones(), D.randn()`...

```py
""" Field and Domain instances """
from topos import Domain, Field


#--- Domain with keys [0, ..., n-1]
n = 12
Dn = Domain(n)

#--- Field creation 
a, b = Dn.randn(), Dn.ones()

#--- Field type holding tensors of shape [n] ---
Rn = Field(Dn)  

#--- Wrap/unwrap torch tensors ---
v  = Rn(torch.zeros([n]))
isinstance(v.data, torch.Tensor) == True
```
Given an index map $\varphi : D \to D'$, the 
_pullback_ $\varphi^* : \mathbb{R}^{D'} \to \mathbb{R}^D$ corresponds to tensor reindexing, 
i.e. $\varphi^*v{\tt [i]}  = v{\tt [\varphi(i)]}$. Such operations are cached as sparse torch matrices by topos, 
computed most efficiently when the index map $\varphi$ is able to map batches of indices (see `Field.cofmap`).

The purpose of `topos` is to describe functions over structured sets of keys. These domains are generally thought of as 
[sheaves](https://wikipedia.org/wiki/sheaves) of finite sets over a discrete base. 

# Sheaves and Functors

A `Sheaf` instance encodes a mapping $F : K \to {\tt Shape}$ from domain keys to tensor shapes. It is viewed as the 
disjoint union domain: 

$$ F = \bigsqcup_{{\tt a} \in K} F({\tt a}) $$

For every ${\tt a} \in K$, the shape $F({\tt a})$ is linked to a specific index range in the underlying vector of ${\tt Field}(F)$ instances. 
The index map is conveniently visualised by calling `F.range()`:
```py
>>> K = ["0", "1", "0-1"]
>>> F = topos.Sheaf(K, lambda s : [2] * len(s.split("-")))
>>> F.range()
Field F :  0 :        [0, 1]
           1 :        [2, 3]
           0-1 :        [[4, 5],
                         [6, 7]]
#-- Equivalent to
>>> F = topos.Sheaf({"0": [2], "1": [2], "0-1": [2, 2]})
```
Because of the obvious performance pit in dictionary lookup, it is much more efficient to assume 
keys may be represented by more efficient data structures, as `Graph` and its subclasses do. 
The situation also becomes more interesting when the set of keys $K$ carries some sort of topological or categorical structure, 
described by a collection of arrows ${\tt a \to b}$. 
In the case of hypergraphs, each key ${\tt a} \in K$ is 
a subset of indices ${\tt a} \subseteq \lbrace 0, \dots, N_{\tt vtx} \rbrace$ and these arrows will for instance describe
inclusion relationships. 

In the above examples, the sheaf $F$ describes the single and joint microstates 
$\sigma_{\tt a}$ of a pair of binary variables, for ${\tt a} \subseteq \lbrace 0, 1 \rbrace$.
There still lacks the mapping from $F_{01} \to F_0$ and $F_{01} \to F_1$, projecting pair states $\sigma_{01} = (\sigma_0, \sigma_1)$ 
onto individual states $\sigma_0$ and $\sigma_1$ (see `topos.FreeFunctor` and below). 

# Graphs, Hypergraphs and Complexes

Most of the interesting `Domain` instances are _graded_, i.e. they hold a list `K.grades = [K[0], K[1], ..., K[N]]` of `Sheaf` instances.

In particular, this is the case of graphs and hypergraphs which store their keys as a list of 2D `torch.longTensor` elements, of increasing last dimension (the degree of the hyperedge ${\tt[i_0, \dots, i_n]}$).

```py
""" Markov chain graph """ 

>>> V = torch.arange(12)
>>> E = torch.stack([V[:-1], V[:-1] + 1], dim=1)
>>> G = topos.Graph([V, E])
>>> G[0].size, G[1].size
12, 11
```

The `Complex` class describes simplicial complexes (and the one you should actually use to describe 1-graphs in the common sense), which means it assumes that all the subsets ${\tt b \subset a}$ (called _faces_) of a region ${\tt a \in K}$, 
should also be contained in $K$ (in particular, 1-edges of $K{\tt[1]}$ can be mapped to vertices of $K{\tt[0]}$).

The simplicial structure of $K$ then defines two dual differential and codifferential (i.e. square-null) operators, 

$$ {\tt Field}(K{\tt[0]}) \overset{d}{\longrightarrow} {\tt Field}(K{\tt[1]}) \overset{d}{\longrightarrow} \dots, $$


$$ {\tt Field}(K{\tt[0]}) \overset{\delta}{\longleftarrow} {\tt Field}(K{\tt[1]}) \overset{\delta}{\longleftarrow} \dots, $$

satisfying $\delta = d^*$, and $d^2 = d \circ d = 0$. The discrete Hodge laplacian on $K$ (which generalises the notion of graph laplacian used in GCNs) is then defined as: 

$$ \Delta = d \delta + \delta d $$

All these maps are internally stored as sparse torch matrices by topos, see `topos.Linear`. They in particular hold references 
to their source and target domain. 
```py
""" Simplicial Complex """

#--- Simplical closure from maximal cells 
>>> K = topos.Complex.simplicial([[0, 1, 2], [1, 2, 3], [3, 4, 5]])

#--- Differential K[0] -> K[1] 
>>> d = K.diff(0)

#--- Codifferential K[1] -> K[0]
>>> delta = K.codiff(1)
>>> (delta.t() - d).norm() == 0
True

#--- Laplacians K[n] -> K[n]
>>> L = [K.laplacian(i) for i in range(3)]
#--- Equivalently, just call K.laplacian(x) to read L[2] from cache
>>> x = K.range(2)
>>> L[2](x)
Field G[2] :  [0, 1, 2] :        0.6672
              [1, 2, 3] :        1.0041
              [3, 4, 5] :        1.0659
```
See [the base module](https://github.com/opeltre/topos/wiki/Base_module) wiki page for more details on the topological and combinatorial operators associated to discrete topological structures. 

# Belief Networks and Graph Neural Networks

See the [bp](https://github.com/opeltre/topos/bp) and [gnn](https://github.com/opeltre/topos/gnn) modules for concrete examples of `Complex` 
and `Nerve` subclasses, used to define belief diffusion algorithms, or to create message-passing and convolutional layers on graphs. 