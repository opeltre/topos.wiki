[hypergraph]:  https://en.wikipedia.org/wiki/Hypergraph
[nerve]:       https://en.wikipedia.org/wiki/Nerve_(category_theory)
[divergence]:  https://en.wikipedia.org/wiki/Divergence
[sheaf]:       https://en.wikipedia.org/wiki/Sheaf_(mathematics)
[dependent product]:https://en.wikipedia.org/wiki/Dependent_type#Pi_type
[dependent sum]:https://en.wikipedia.org/wiki/Dependent_type#Sigma_type
[hopfield]:https://en.wikipedia.org/wiki/Hopfield_network
[ising]: https://en.wikipedia.org/wiki/Ising_model 

## Domain 

The base `Domain` class describes a 1 dimensional size, 
and its `Field` simply holds Pytorch vectors. 

```py
>>> D = Domain(6)
>>> x = D.range()
Field D : [0, 1, 2, 3, 4, 5]
```
## Sheaves

The `Sheaf` class is a generic base class for finite 
domains defined as a [dependent sum] type (i.e. a disjoint union):

$$ F(K) = \bigsqcup_{a \in K} F_a $$

The type constructor $F : K \to {\tt Domain}$ may be given as a dictionary of shapes, a list, a lambda function... 
```py
""" Sheaf creation """
 
K = ['i', 'j', 'ij']
FK = [[3], [3], [3-3]] 

#--- Equivalent constructors ---
F = topos.Sheaf(K, FK)
F = topos.Sheaf({a: Fa for a, Fa in zip(K, FK)})
F = topos.Sheaf(K, lambda key : [3] * len(key))
```
This means that points of $F(K)$ are key-value pairs
$({\tt a}, x_{\tt a})$ for ${\tt a}$ in a set of keys $K$ and $x_{\tt a}$ in the finite set $F_{\tt a}$.
A sheaf with scalar coefficients, i.e. with a point above each key, called trivial) is constructed by default. 

In the above forms, the `Sheaf` instance will store a dictionary `F.idx` and two lists `F.begin`, `F.sizes` 
allowing to retrieve the the index range of any key, i.e. pointers inside the 1D `torch.Tensor` held in `Field(F)` instances. 
This index map is conveniently visualised by a call to `F.range()`: 
```py 
>>> F.range()
Field Ω :  ij :        [[0, 1, 2],
                        [3, 4, 5],
                        [6, 7, 8]]
           i :        [ 9, 10, 11]
           j :        [12, 13, 14]
```

Letting `i = F.idx[a]`, the local index range of a key `a` is retrieved from `F.begin[i]` and `F.sizes[i]`. 
Because dictionary lookup is orders of magnitudes slower than list lookup, such sheaf instances are not meant for large sizes. 
`Graph` instances instead stack keys in `torch.LongTensor` attributes. 


## (Hyper)graphs

The `Graph` class (which should be called [Hypergraph][hypergraph]) 
is a base class for sheaves `G` whose keys can be represented by (positive) `torch.LongTensor` 
instances of shape `(len(G[k].keys),  k + 1)`. In particular
`G` is a _graded_ sheaf instance with fibers `G[0], ..., G[G.dim]` each containing `len(G[k].keys)` regions of cardinal `k + 1`, also called _hyperedges_ of dimension `k`. 
Instantiating large graph instances is much faster than large sheaf instances, as they enable to leverage on Pytorch's sparse matrix library. 

A 1-graph `G` can for instance be created by:
```py
from topos import Graph
G0 = [0, 1, 2, 3]
G1 = [[0, 1], [0, 2], [0, 3]]
G = Graph([G0, G1])
```
The resulting `Sheaf` instance has two keys 0 and 1 pointing to graded components of size `G.sizes[k]` and begining at `G.begin[k]`:
```py
>>> G.range()
Field G :  0 :  [0] :        0
                [1] :        1
                [2] :        2
                [3] :        3
               
           1 :  [0, 1] :        4
                [0, 2] :        5
                [0, 3] :        6
```
A general n-graph `G` defines n+1 sparse adjacency tensors `G.adj[k]` of 
dimension `k + 1` for k = 0, ..., n. Sparse tensors `G.idx[k]` of identical shapes allow for fast index access (sometimes by custom routines defined in [core/sparse.py](topos/core/sparse.py), thanks to Astrid Klipfel). This is particularly useful during the computation of topological 
operators when `G` is equipped with additional structure. 

A functor-valued graph `GF = Graph(G, F)` 
can be defined given a functor `F` that maps (1) every region `a` 
to a shape `F(a)` and (2) every strict inclusion relation `a > b` to an index map `F.fmap([a, b])`. See [functors](#functors) for more details on functor creation. A canonical example is given by free functors, i.e. 
mapping every region to a cartesian product of atomic microstates. 
```py
from topos import FreeFunctor
#--- Each vertex has 3 degrees of freedom ---
F = FreeFunctor(3)
#--- Shape [3, 3] on edges ---
GF = Graph(G, F)
```

## Simplicial complexes

The `Complex` class inherits from `Graph` and is used to represent graphs `K` such that for every region `a` in `K`, any subregion `b` of `a` also belongs to `K`. The simplest way to define a simplicial complex is via the `simplicial` class method:
```py
from topos import Complex
#--- Simplicial closure ---
K = Complex.simplicial([[0, 1, 2], [1, 2, 3]])
```
The functor-valued simplicial complex `KF` associated to a functor `F` can then be created by:
```py
KF = Complex(K, F)
```
Because the `Complex` constructor does not compute simplicial closures by default, be sure to provide a simplicially closed set of keys `K` when using the latter form. 

Simplicial complex contain all the structure required for differential calculus. This means every complex defines a degree 1 linear map $d$ mapping k-fields to (k+1)-fields for all k, and satisfying
the fundamental equation $d^2 = d \circ d = 0$. 

```py
d0 = K.diff(0)
d1 = K.diff(1)
# d1 @ d0 : Field K[0] -> Field K[2]
K.zeros(2) == d1 @ d0 @ K.randn(0) 
```

When `K` has scalar or constant coefficients, 
the first differential `K.diff(0)` from `K[0]` to `K[1]` simply maps a function on vertices to a function on directed edges by computing differences between end points. Edge features may also to be mapped to vertex features by a given functor. Its pullback then maps vertex observables to edge observables, allowing for a differential to be defined. The fundamental example consists of the `FreeFunctor` mapping every region $\mathrm{a} \subseteq \Omega$ to a local cartesian product 
$E_{\mathrm{a}} = \prod_{i \in \mathrm{a}} E_i$. 

The tranposed operator `K.codiff(k+1) = K.diff(k).t()` decreases degree by 1 and involves the linear adjoints of functorial maps when `K` is equipped with functorial coefficients (this means `Field(K)` is identified with its linear dual by the canonical metric of $\mathbb{R}^{\tt K.size}$). In the case of a 1-complex `K`, the codifferential `K.codiff(1)` 
is the discrete divergence operator, aggregating directed edge values onto source and target vertices with opposite signs.

Note that differential operators are not computed upon complex creation but cached for reuse when called for the first time instead. Calling `K.diff(x)` on a degree k field instance will look for the operator `K.diff(k)` before 
applying it on the input field. 

```py
#--- K.diff(0) is added to K[0]._cache ---
>>> K.diff(0)
Linear K[0] -> K[1] : d
#--- Degree 0 random field ---
>>> x = K.randn(0)
#--- Lookup for K[x.degree]._cache["d"] ---
>>> K.diff(x)
Field K[1] : ...
```


## Nerves 

![nerve](https://github.com/opeltre/topos/assets/25120542/f05b9108-a1cf-4126-b051-4b9910a9c584)

Nerve instance both leverage on the simplicial structure of `Complex` instances on the partial order structure of the underlying `Hypergraph` instance. 

They are best constructed by calling `Graph.classify()`.