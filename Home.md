Welcome to the topos wiki!

These pages describe the main data structures handled by [topos](https://github.com/opeltre/topos). 

- [Quickstart](quickstart)
- [Field and Domain instances](Fields_and_Domains)
- [Domains in the `base` module](Domains_in_base)
- [Operations on fields](Field_operations)(

Fields represent functions $f \in \mathbb{R}^D$ on a discrete set of keys $D$, its domain.
They interally wrap a 1D `torch.Tensor` instance, which can be moved to GPU.

The situation gets interesting when $D$ represents a topological structure, e.g. a graph (or more generally, 
a discrete sheaf over a hypergraph). The `topos.base` module implements diverse domain classes with increasing structure. 

The main purpose of `topos.Domain` instances is to provide constructors for natural topological and combinatorial operators on fields, 
cached as sparse 2D `torch.Tensor` instance (note that sparse tensors in Pytorch are in beta state). 
