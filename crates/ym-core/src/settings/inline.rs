//! Inlining a Reference Grade container at plan time (`docs/35` section 3.1).
//!
//! [`NodeGraph::inlined`] puts the inner nodes of every live container in the container's place and gives the render a plain
//! graph of the same nodes placed by hand: the compiler, the fuser, the registers, the keys and the caches never see a
//! container. The plan ids of the inner nodes are made from the **path** (the container's id and the inner id) and from nothing
//! else, so an edit elsewhere in the photo's graph never changes the plan id or the cache key of an inner node.
//!
//! * The links into the container go to whatever the inner Input feeds; whatever feeds the inner Output goes where the container's
//!   outputs went. The key ports follow `docs/35` section 2.3: the inner Input's key is the key that arrives, and the container's key
//!   out is what the inner Output's key port receives, or the key that came in.
//! * A bypassed container, and one whose inner graph is Input → Output, inline nothing.
//! * A Strength below 1 adds one implicit Layer in Normal mode (input 1 the container's input picture, input 2 the inner result, as
//!   it is linked in, opacity the Strength) with the id of path `(container, 0)`. Its input 2 is read **as linked in**: the alpha
//!   is the Strength alone, never the `m` of the node that feeds the inner Output ([`NodeGraph::implicit_layer`]). Strength 1 adds no
//!   step.
//! * The inner nodes sit at the container's place: their `pos` is the container's, plus a rank that is the order of the inner
//!   `pos`, then the inner id, so that ties break in that order.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use super::DevelopSettings;
use super::graph::{NodeGraph, NodeId, NodeKind, NodeLink, NodeRef, Port};
use super::mixers::{BlendMode, LayerNode, MixerNode};

/// The step of the rank added to the `y` of an inner node's place: a power of two, so that it is exact, and far above the spacing of
/// the numbers a card's place has.
const RANK_STEP: f64 = 1.0 / 16_777_216.0;

/// What [`NodeGraph::inlined`] did to one container, for the thumbnail and the mask view by path.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct InlinedContainer {
    /// Where the container's picture output went: the port of the flat graph that stands for it.
    pub(crate) picture: NodeRef,
    /// Where its key output went; `None` when nothing gives a key.
    pub(crate) key: Option<NodeRef>,
    /// The plan id of each inner node, by inner id. Empty for a container that inlined nothing.
    pub(crate) inner: BTreeMap<u32, u32>,
}

/// What [`NodeGraph::inlined`] did: empty for a graph read from a document.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct InlineMap {
    /// The ids of the implicit Strength layers.
    pub(crate) implicit: BTreeSet<u32>,
    /// The containers that were inlined, by id.
    pub(crate) containers: BTreeMap<u32, InlinedContainer>,
}

/// The plan id of the inner node `inner` of container `container`, when both are small enough to have a place of their own: the top
/// bit (no id of a photo's graph has it), the container in 15 bits and the inner id in 16. `None` past that, where
/// [`NodeGraph::inlined`] takes the next free id from a hash of the path.
fn packed_plan_id(container: u32, inner: u32) -> Option<u32> {
    (container <= 0x7FFF && inner <= 0xFFFF).then_some(0x8000_0000 | (container << 16) | inner)
}

/// A hash of a path into the ids that have the top bit, for the ids too large to be packed.
fn hashed_plan_id(container: u32, inner: u32) -> u32 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in container
        .to_le_bytes()
        .into_iter()
        .chain(inner.to_le_bytes())
    {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    0x8000_0000 | ((h ^ (h >> 31)) as u32 & 0x7FFF_FFFF)
}

/// The plan ids of `paths` (container, inner), each made from its path alone, and in the one case where two paths would share
/// an id (a hash of two paths that are too large to be packed), the later path in order takes the next free id.
fn plan_ids(paths: &BTreeSet<(u32, u32)>) -> BTreeMap<(u32, u32), u32> {
    let mut ids = BTreeMap::new();
    let mut used = BTreeSet::new();
    // The paths that pack come first: their ids are what they are whatever else is in the graph.
    for &(c, i) in paths {
        if let Some(id) = packed_plan_id(c, i) {
            used.insert(id);
            ids.insert((c, i), id);
        }
    }
    for &(c, i) in paths {
        if ids.contains_key(&(c, i)) {
            continue;
        }
        let mut id = hashed_plan_id(c, i);
        while !used.insert(id) {
            id = 0x8000_0000 | (id.wrapping_add(1) & 0x7FFF_FFFF);
        }
        ids.insert((c, i), id);
    }
    ids
}

/// The plan id of the implicit Strength layer of a container: the path `(container, 0)`, which no inner node has (an inner id is 1
/// or more).
fn strength_id(container: u32, ids: &BTreeMap<(u32, u32), u32>) -> u32 {
    ids.get(&(container, 0)).copied().unwrap_or(0)
}

impl DevelopSettings {
    /// The settings the render plans: these with every live Reference Grade container replaced by its inner nodes
    /// ([`NodeGraph::inlined`]); borrowed as they are when there is none.
    #[must_use]
    pub fn inlined(&self) -> Cow<'_, DevelopSettings> {
        match self.nodes.inlined() {
            Cow::Borrowed(_) => Cow::Borrowed(self),
            Cow::Owned(nodes) => Cow::Owned(DevelopSettings { nodes }),
        }
    }
}

impl NodeGraph {
    /// The graph the render plans: this graph with every live Reference Grade container replaced by its inner nodes (`docs/35`
    /// section 3.1). A graph with no container is borrowed as it is, so a photo that has none pays nothing and the result of
    /// inlining a flat graph is itself.
    ///
    /// The result is for the compiler and its keys only: it is not a graph a document can hold (its ids are plan ids, and it can hold
    /// more than 64 nodes), and it is never written.
    #[must_use]
    pub fn inlined(&self) -> Cow<'_, NodeGraph> {
        if self.agent_grades.is_empty() {
            return Cow::Borrowed(self);
        }
        Cow::Owned(self.build_flat())
    }

    /// Whether this graph was made by [`NodeGraph::inlined`] from one that held containers.
    #[must_use]
    pub fn is_inlined(&self) -> bool {
        !self.inlined.containers.is_empty()
    }

    /// The plan id of node `node` of the photo's graph as the render sees it, or of the inner node `inner` of container `node`
    /// (`None` when there is no such node, or the container inlined nothing). Call it on the inlined graph: an ordinary node keeps
    /// its id, and a container has no plan id of its own (its picture is [`NodeGraph::inlined_picture`]).
    #[must_use]
    pub fn plan_id(&self, node: u32, inner: Option<u32>) -> Option<u32> {
        match inner {
            Some(i) => self.inlined.containers.get(&node)?.inner.get(&i).copied(),
            None if self.inlined.containers.contains_key(&node) => None,
            None => Some(node),
        }
    }

    /// Where the picture output of container `container` went in the inlined graph: the port that carries its result (an inner
    /// node's, the implicit Strength layer's, or what fed the container when it inlined nothing).
    #[must_use]
    pub fn inlined_picture(&self, container: u32) -> Option<&NodeRef> {
        self.inlined.containers.get(&container).map(|c| &c.picture)
    }

    /// The ids of the containers the inlining replaced, in order.
    #[must_use]
    pub fn inlined_containers(&self) -> Vec<u32> {
        self.inlined.containers.keys().copied().collect()
    }

    /// The containers the inlining replaced, with their inner ids and the plan ids they got: `(container, inner, plan id)`.
    #[must_use]
    pub fn inlined_paths(&self) -> Vec<(u32, u32, u32)> {
        self.inlined
            .containers
            .iter()
            .flat_map(|(c, i)| i.inner.iter().map(move |(inner, plan)| (*c, *inner, *plan)))
            .collect()
    }

    /// Whether the Layer with this id is an implicit Strength layer of the inlining: its inputs above the first are read as they are
    /// linked in (the picture after the feeding node's mask blend, alpha the opacity alone), whatever kind of node feeds them.
    #[must_use]
    pub fn implicit_layer(&self, id: u32) -> bool {
        self.inlined.implicit.contains(&id)
    }

    fn build_flat(&self) -> NodeGraph {
        // The paths of every inner numbered node of a container that inlines something, and the Strength layers.
        let mut paths: BTreeSet<(u32, u32)> = BTreeSet::new();
        for (c, node) in &self.agent_grades {
            if node.is_inert() {
                continue;
            }
            paths.extend(node.graph.numbered().into_iter().map(|(i, _)| (*c, i)));
            if node.strength < 1.0 {
                paths.insert((*c, 0));
            }
        }
        let ids = plan_ids(&paths);
        let ctx = Ctx {
            graph: self,
            ids: &ids,
        };
        let mut flat = self.clone();
        flat.agent_grades.clear();
        flat.links.clear();
        flat.inlined = InlineMap::default();
        let mut memo: BTreeMap<u32, (NodeRef, Option<NodeRef>)> = BTreeMap::new();
        // The links of the photo's graph that do not end in a container, from where their source went.
        for l in &self.links {
            if let NodeId::Corrector(n) = l.to.node
                && self.agent_grades.contains_key(&n)
            {
                continue;
            }
            if let Some(from) = ctx.resolve(&l.from, &mut memo, 0) {
                flat.links.push(NodeLink {
                    from,
                    to: l.to.clone(),
                });
            }
        }
        for (c, node) in &self.agent_grades {
            let (picture, key) = ctx.container_out(*c, &mut memo, 0);
            let mut inlined = InlinedContainer {
                picture,
                key,
                inner: BTreeMap::new(),
            };
            if !node.is_inert() {
                let s_pic = ctx.feeder_picture(*c, &mut memo, 0);
                let s_key = ctx.feeder_key(*c, &mut memo, 0);
                let at = node.pos;
                // The inner nodes at the container's place, in the order of their own places.
                let mut order: Vec<(u32, NodeKind)> = node.graph.numbered();
                order.sort_by(|(a, _), (b, _)| {
                    let pa = node.graph.pos(NodeId::Corrector(*a)).unwrap_or([0.0, 0.0]);
                    let pb = node.graph.pos(NodeId::Corrector(*b)).unwrap_or([0.0, 0.0]);
                    pa[0]
                        .total_cmp(&pb[0])
                        .then(pa[1].total_cmp(&pb[1]))
                        .then(a.cmp(b))
                });
                for (rank, (i, _)) in order.iter().enumerate() {
                    let Some(plan) = ids.get(&(*c, *i)).copied() else {
                        continue;
                    };
                    inlined.inner.insert(*i, plan);
                    let place = [at[0], at[1] + rank as f64 * RANK_STEP];
                    flat.take_inner_node(&node.graph, *i, plan, place);
                }
                for il in &node.graph.links {
                    if il.to.node == NodeId::Output {
                        continue;
                    }
                    let NodeId::Corrector(j) = il.to.node else {
                        continue;
                    };
                    let Some(&to_plan) = ids.get(&(*c, j)) else {
                        continue;
                    };
                    let Some(from) = ctx.inner_ref(*c, &il.from, &s_pic, s_key.as_ref()) else {
                        continue;
                    };
                    flat.links.push(NodeLink {
                        from,
                        to: NodeRef {
                            node: NodeId::Corrector(to_plan),
                            port: il.to.port.clone(),
                        },
                    });
                }
                if node.strength < 1.0 {
                    let id = strength_id(*c, &ids);
                    let layer = LayerNode {
                        name: "Strength".to_owned(),
                        bypass: false,
                        pos: at,
                        mode: BlendMode::Normal,
                        opacity: node.strength,
                        note: String::new(),
                    };
                    flat.mixers.insert(id, MixerNode::Layer(layer));
                    flat.inlined.implicit.insert(id);
                    let result = ctx.inner_result(*c, &s_pic, s_key.as_ref());
                    flat.links.push(NodeLink {
                        from: s_pic,
                        to: NodeRef {
                            node: NodeId::Corrector(id),
                            port: Port::PictureN(1),
                        },
                    });
                    flat.links.push(NodeLink {
                        from: result,
                        to: NodeRef {
                            node: NodeId::Corrector(id),
                            port: Port::PictureN(2),
                        },
                    });
                }
            }
            flat.inlined.containers.insert(*c, inlined);
        }
        flat.sort_links();
        flat
    }

    /// Copies inner node `id` of `inner` into this (flat) graph under the plan id `plan`, at `pos`.
    pub(super) fn take_inner_node(&mut self, inner: &NodeGraph, id: u32, plan: u32, pos: [f64; 2]) {
        if let Some(n) = inner.corrector(id) {
            let mut n = n.clone();
            n.pos = pos;
            self.extra.insert(plan, n);
        } else if let Some(n) = inner.film(id) {
            let mut n = n.clone();
            n.pos = pos;
            self.films.insert(plan, n);
        } else if let Some(n) = inner.face_refinement(id) {
            let mut n = n.clone();
            n.pos = pos;
            self.faces.insert(plan, n);
        } else if let Some(n) = inner.color_uniform(id) {
            let mut n = n.clone();
            n.pos = pos;
            self.uniforms.insert(plan, n);
        } else if let Some(n) = inner.blur(id) {
            let mut n = n.clone();
            n.pos = pos;
            self.blurs.insert(plan, n);
        } else if let Some(n) = inner.relight(id) {
            let mut n = n.clone();
            n.pos = pos;
            self.relights.insert(plan, n);
        } else if let Some(n) = inner.mixer(id) {
            let mut n = n.clone();
            *n.pos_mut() = pos;
            self.mixers.insert(plan, n);
        }
    }
}

/// What resolving a container's links needs: the photo's graph and the plan ids.
struct Ctx<'a> {
    graph: &'a NodeGraph,
    ids: &'a BTreeMap<(u32, u32), u32>,
}

impl Ctx<'_> {
    /// The source of the link into `to`, from where it went (`None`: no link).
    fn feeder(
        &self,
        to: &NodeRef,
        memo: &mut BTreeMap<u32, (NodeRef, Option<NodeRef>)>,
        depth: usize,
    ) -> Option<NodeRef> {
        let link = self.graph.links.iter().find(|l| l.to == *to)?;
        self.resolve(&link.from, memo, depth)
    }

    /// What feeds container `c`'s picture input: the Input's picture when nothing is linked (a node with no link reads it).
    fn feeder_picture(
        &self,
        c: u32,
        memo: &mut BTreeMap<u32, (NodeRef, Option<NodeRef>)>,
        depth: usize,
    ) -> NodeRef {
        self.feeder(&NodeRef::picture(NodeId::Corrector(c)), memo, depth)
            .unwrap_or_else(|| NodeRef::picture(NodeId::Input))
    }

    /// What feeds container `c`'s key input.
    fn feeder_key(
        &self,
        c: u32,
        memo: &mut BTreeMap<u32, (NodeRef, Option<NodeRef>)>,
        depth: usize,
    ) -> Option<NodeRef> {
        self.feeder(&NodeRef::key(NodeId::Corrector(c)), memo, depth)
    }

    /// An output port of the photo's graph as the flat graph has it: a container's ports are where its results went, any other
    /// port is itself. `None` for a key that nothing gives.
    fn resolve(
        &self,
        from: &NodeRef,
        memo: &mut BTreeMap<u32, (NodeRef, Option<NodeRef>)>,
        depth: usize,
    ) -> Option<NodeRef> {
        match from.node {
            NodeId::Corrector(n) if self.graph.agent_grades.contains_key(&n) => {
                let (picture, key) = self.container_out(n, memo, depth);
                match from.port {
                    Port::Picture => Some(picture),
                    Port::Key => key,
                    _ => None,
                }
            }
            _ => Some(from.clone()),
        }
    }

    /// Where container `c`'s picture and key outputs went.
    fn container_out(
        &self,
        c: u32,
        memo: &mut BTreeMap<u32, (NodeRef, Option<NodeRef>)>,
        depth: usize,
    ) -> (NodeRef, Option<NodeRef>) {
        if let Some(done) = memo.get(&c) {
            return done.clone();
        }
        // A validated graph has no circle; a chain of containers is as long as the number of them.
        let input = NodeRef::picture(NodeId::Input);
        if depth > self.graph.agent_grades.len() {
            return (input, None);
        }
        let s_pic = self.feeder_picture(c, memo, depth + 1);
        let s_key = self.feeder_key(c, memo, depth + 1);
        let out = match self.graph.agent_grades.get(&c) {
            Some(node) if !node.is_inert() => {
                let key = self.inner_key(c, &s_pic, s_key.as_ref());
                if node.strength < 1.0 {
                    let id = strength_id(c, self.ids);
                    (NodeRef::picture(NodeId::Corrector(id)), key)
                } else {
                    (self.inner_result(c, &s_pic, s_key.as_ref()), key)
                }
            }
            _ => (s_pic, s_key),
        };
        memo.insert(c, out.clone());
        out
    }

    /// The flat port of the inner node port `from` of container `c`: the inner Input's picture and key are what feed the container,
    /// anything else is the inner node under its plan id. `None` for the inner Input's key when no key arrives.
    fn inner_ref(
        &self,
        c: u32,
        from: &NodeRef,
        s_pic: &NodeRef,
        s_key: Option<&NodeRef>,
    ) -> Option<NodeRef> {
        match from.node {
            NodeId::Input => match from.port {
                Port::Picture => Some(s_pic.clone()),
                Port::Key => s_key.cloned(),
                _ => None,
            },
            NodeId::Output => None,
            NodeId::Corrector(i) => {
                let plan = *self.ids.get(&(c, i))?;
                Some(NodeRef {
                    node: NodeId::Corrector(plan),
                    port: from.port.clone(),
                })
            }
        }
    }

    /// What feeds the inner Output's picture, as a flat port: the inner result.
    fn inner_result(&self, c: u32, s_pic: &NodeRef, s_key: Option<&NodeRef>) -> NodeRef {
        let inner = self.graph.agent_grades.get(&c).map(|n| &n.graph);
        inner
            .and_then(|g| {
                g.links
                    .iter()
                    .find(|l| l.to == NodeRef::picture(NodeId::Output))
            })
            .and_then(|l| self.inner_ref(c, &l.from, s_pic, s_key))
            .unwrap_or_else(|| s_pic.clone())
    }

    /// What the inner Output's key port receives, as a flat port; the key that came in when nothing is linked there.
    fn inner_key(&self, c: u32, s_pic: &NodeRef, s_key: Option<&NodeRef>) -> Option<NodeRef> {
        let inner = self.graph.agent_grades.get(&c).map(|n| &n.graph);
        match inner.and_then(|g| {
            g.links
                .iter()
                .find(|l| l.to == NodeRef::key(NodeId::Output))
        }) {
            Some(l) => self.inner_ref(c, &l.from, s_pic, s_key),
            None => s_key.cloned(),
        }
    }
}
