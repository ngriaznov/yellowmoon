//! Ungroup (`docs/35` section 4.5): the inner nodes of a Reference Grade container become ordinary nodes of the photo's graph in
//! the container's place, and the render does not change by a bit.
//!
//! The nodes get new ids (the next free ones, in the order of the inner places, as the render breaks ties), keep their names, notes
//! and settings, and are linked as they were inside, the inner Input being what fed the container and the inner Output what went on
//! from it. A Strength below 1 becomes what the render made of it: a Layer **"Strength"** in Normal mode at that opacity, over
//! what fed the container, with the inner result on its input 2 through a Parallel **"Pass"** of one input. The Pass is what keeps
//! the bits: a Layer reads an input as the picture after the feeding node's mask blend with the alpha of that mask times its own
//! opacity, and the container's Strength is the opacity alone ([`NodeGraph::implicit_layer`]); the Pass carries the blended picture
//! on and has no mask. A bypassed container, or one that passes its picture through, becomes its nodes as a branch that nothing
//! reads, and what fed it feeds what it fed.

use std::collections::BTreeMap;

use super::graph::{GraphError, NodeGraph, NodeId, NodeLink, NodeRef, Port};
use super::mixers::{BlendMode, LayerNode, MixerNode, ParallelNode};
use super::patch::SettingsPatch;
use super::{DevelopSettings, SettingsError};

/// What ungrouping a container did.
#[derive(Debug, Clone, PartialEq)]
pub struct Ungrouped {
    /// The patch that turns the photo's settings into the ungrouped ones: removes the container, adds its nodes whole and sets the
    /// links. One undo step; [`SettingsPatch::between`] of the two settings undoes it.
    pub patch: SettingsPatch,
    /// The photo's settings after the patch.
    pub settings: DevelopSettings,
    /// The new id of each inner node, by inner id.
    pub ids: BTreeMap<u32, u32>,
    /// The ids of the Layer "Strength" and the Parallel "Pass" that stand for a Strength below 1.
    pub strength: Option<(u32, u32)>,
}

impl DevelopSettings {
    /// Ungroups container `container` ([`Ungrouped`]).
    ///
    /// # Errors
    ///
    /// [`GraphError::NotAContainer`] when `container` is not a Reference Grade of this photo; a [`SettingsError`] of the graph rules
    /// when the result would break them (the photo would have more than 64 nodes).
    pub fn ungrouped(&self, container: u32) -> Result<Ungrouped, SettingsError> {
        let Some(node) = self.nodes.agent_grades.get(&container) else {
            return Err(GraphError::NotAContainer(container.to_string()).into());
        };
        let g = &self.nodes;
        let at = node.pos;
        // The inner nodes in the order of their places, as the render breaks ties, and the next free ids in that order.
        let mut order: Vec<u32> = node.graph.numbered().into_iter().map(|(i, _)| i).collect();
        let place = |i: u32| node.graph.pos(NodeId::Corrector(i)).unwrap_or([0.0, 0.0]);
        order.sort_by(|a, b| {
            let (pa, pb) = (place(*a), place(*b));
            pa[0]
                .total_cmp(&pb[0])
                .then(pa[1].total_cmp(&pb[1]))
                .then(a.cmp(b))
        });
        let mut next = g
            .numbered()
            .into_iter()
            .map(|(i, _)| i)
            .max()
            .unwrap_or(1)
            .max(container);
        let mut ids = BTreeMap::new();
        for i in &order {
            next = next.saturating_add(1);
            ids.insert(*i, next);
        }
        // The nodes keep their places relative to each other, from the container's own.
        let origin = order.iter().fold([f64::MAX, f64::MAX], |m, i| {
            let p = place(*i);
            [m[0].min(p[0]), m[1].min(p[1])]
        });
        let mut right = at[0];

        let mut after = self.clone();
        after.nodes.agent_grades.remove(&container);
        for i in &order {
            let p = place(*i);
            let pos = [at[0] + (p[0] - origin[0]), at[1] + (p[1] - origin[1])];
            right = right.max(pos[0]);
            after.nodes.take_inner_node(&node.graph, *i, ids[i], pos);
        }

        // What fed the container, and what goes on from it.
        let s_pic = g
            .links
            .iter()
            .find(|l| l.to == NodeRef::picture(NodeId::Corrector(container)))
            .map_or_else(|| NodeRef::picture(NodeId::Input), |l| l.from.clone());
        let s_key = g
            .links
            .iter()
            .find(|l| l.to == NodeRef::key(NodeId::Corrector(container)))
            .map(|l| l.from.clone());
        let inner_ref = |from: &NodeRef| -> Option<NodeRef> {
            match from.node {
                NodeId::Input => match from.port {
                    Port::Picture => Some(s_pic.clone()),
                    Port::Key => s_key.clone(),
                    _ => None,
                },
                NodeId::Output => None,
                NodeId::Corrector(i) => Some(NodeRef {
                    node: NodeId::Corrector(*ids.get(&i)?),
                    port: from.port.clone(),
                }),
            }
        };
        let feeding = |port: NodeRef| {
            node.graph
                .links
                .iter()
                .find(|l| l.to == port)
                .and_then(|l| inner_ref(&l.from))
        };
        let result = feeding(NodeRef::picture(NodeId::Output)).unwrap_or_else(|| s_pic.clone());
        let inert = node.is_inert();
        let mut strength = None;
        let mut extra: Vec<NodeLink> = Vec::new();
        let (picture_out, key_out) = if inert {
            (s_pic.clone(), s_key.clone())
        } else {
            let key = match feeding(NodeRef::key(NodeId::Output)) {
                Some(k) => Some(k),
                None => s_key.clone(),
            };
            if node.strength < 1.0 {
                next = next.saturating_add(1);
                let pass = next;
                next = next.saturating_add(1);
                let layer = next;
                after.nodes.mixers.insert(
                    pass,
                    MixerNode::Parallel(ParallelNode {
                        name: "Pass".to_owned(),
                        pos: [right + 1.0, at[1]],
                        ..ParallelNode::default()
                    }),
                );
                after.nodes.mixers.insert(
                    layer,
                    MixerNode::Layer(LayerNode {
                        name: "Strength".to_owned(),
                        pos: [right + 2.0, at[1]],
                        mode: BlendMode::Normal,
                        opacity: node.strength,
                        ..LayerNode::default()
                    }),
                );
                let to = |id: u32, n: u8| NodeRef {
                    node: NodeId::Corrector(id),
                    port: Port::PictureN(n),
                };
                extra.push(NodeLink {
                    from: result.clone(),
                    to: to(pass, 1),
                });
                extra.push(NodeLink {
                    from: s_pic.clone(),
                    to: to(layer, 1),
                });
                extra.push(NodeLink {
                    from: NodeRef::picture(NodeId::Corrector(pass)),
                    to: to(layer, 2),
                });
                strength = Some((layer, pass));
                (NodeRef::picture(NodeId::Corrector(layer)), key)
            } else {
                (result, key)
            }
        };

        // The links: the photo's, with the container's ports replaced; then the inner ones; then the Strength ones.
        let is_container = |n: &NodeRef| n.node == NodeId::Corrector(container);
        let mut links: Vec<NodeLink> = Vec::new();
        for l in &g.links {
            if is_container(&l.to) {
                continue;
            }
            if is_container(&l.from) {
                let from = match l.from.port {
                    Port::Picture => Some(picture_out.clone()),
                    Port::Key => key_out.clone(),
                    _ => None,
                };
                if let Some(from) = from {
                    links.push(NodeLink {
                        from,
                        to: l.to.clone(),
                    });
                }
            } else {
                links.push(l.clone());
            }
        }
        for il in &node.graph.links {
            let NodeId::Corrector(j) = il.to.node else {
                continue;
            };
            let (Some(&to), Some(from)) = (ids.get(&j), inner_ref(&il.from)) else {
                continue;
            };
            links.push(NodeLink {
                from,
                to: NodeRef {
                    node: NodeId::Corrector(to),
                    port: il.to.port.clone(),
                },
            });
        }
        links.extend(extra);
        after.nodes.links = links;
        after.nodes.sort_links();

        let (settings, _) = after.validated()?;
        let patch = SettingsPatch::between(self, &settings);
        Ok(Ungrouped {
            patch,
            settings,
            ids,
            strength,
        })
    }
}

impl SettingsPatch {
    /// The patch that ungroups container `container` of `settings` ([`DevelopSettings::ungrouped`]).
    ///
    /// # Errors
    ///
    /// As [`DevelopSettings::ungrouped`].
    pub fn ungroup(settings: &DevelopSettings, container: u32) -> Result<Self, SettingsError> {
        settings.ungrouped(container).map(|u| u.patch)
    }
}

impl NodeGraph {
    /// Whether this graph has container `id`.
    #[must_use]
    pub fn has_container(&self, id: u32) -> bool {
        self.agent_grades.contains_key(&id)
    }
}
