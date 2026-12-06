//! `DepthVideoStream`: depth carried in the luma plane of a video stream.
//!
//! Out-of-tree scaffolding: a custom archetype made of built-in component types, deleted once `DepthVideoStream`
//! ships in Rerun. Its descriptors are those of the in-tree prototype (`rerun.archetypes.DepthVideoStream`), so a
//! recording works in both viewers. The Python helper in `depth_video_viewer/log.py` writes them with the stock SDK.
//!
//! All fields except `sample` are typically logged statically once per entity; `sample` is logged once per frame,
//! as for `VideoStream`:
//! - `codec` (required): only AV1 decodes at full bit depth here;
//! - `sample`: one AV1 temporal unit per frame, no B-frames;
//! - `meter`: decoded units per meter, `1000 / u` for codes in units of `u` millimetres (default 1000);
//! - `colormap` (default: Rerun's depth colormap);
//! - `depth_range`: visible range in decoded units (default `[0, 2^bit_depth - 1]`);
//! - `point_fill_ratio`: 3D point radius as a fraction of the projected pixel size;
//! - `magnification_filter`: the 2D image's filter when zoomed in, as for `DepthImage` (default nearest);
//! - `color_reference`: an entity whose `VideoStream` is registered to the depth pixel grid; the 3D cloud takes its
//!   colours from that frame instead of the colormap (Rerun's `VideoFrameReference::video_reference` idiom).
//!
//! Each optional field has a viewer fallback (`register_fallbacks`), so the selection panel shows the value in effect.

use re_viewer::external::re_sdk_types::{
    ArchetypeName, Component as _, ComponentDescriptor, ComponentIdentifier, ComponentType,
    components,
    reflection::{ArchetypeFieldFlags, ArchetypeFieldReflection, ArchetypeReflection},
};

/// The archetype name the descriptors carry.
pub const ARCHETYPE: &str = "rerun.archetypes.DepthVideoStream";

#[derive(Clone, Copy)]
pub enum Field {
    Codec,
    Sample,
    Meter,
    Colormap,
    DepthRange,
    PointFillRatio,
    MagnificationFilter,
    ColorReference,
}

impl Field {
    const ALL: [Self; 8] = [
        Self::Codec,
        Self::Sample,
        Self::Meter,
        Self::Colormap,
        Self::DepthRange,
        Self::PointFillRatio,
        Self::MagnificationFilter,
        Self::ColorReference,
    ];

    /// Field name and component type.
    fn name_and_type(self) -> (&'static str, ComponentType) {
        match self {
            Self::Codec => ("codec", components::VideoCodec::name()),
            Self::Sample => ("sample", components::VideoSample::name()),
            Self::Meter => ("meter", components::DepthMeter::name()),
            Self::Colormap => ("colormap", components::Colormap::name()),
            Self::DepthRange => ("depth_range", components::ValueRange::name()),
            Self::PointFillRatio => ("point_fill_ratio", components::FillRatio::name()),
            Self::MagnificationFilter => (
                "magnification_filter",
                components::MagnificationFilter::name(),
            ),
            Self::ColorReference => ("color_reference", components::EntityPath::name()),
        }
    }

    pub fn descriptor(self) -> ComponentDescriptor {
        let (field, component_type) = self.name_and_type();
        let archetype = ArchetypeName::from(ARCHETYPE);
        ComponentDescriptor {
            archetype: Some(archetype),
            component: ComponentIdentifier::from_archetype_field(archetype, field),
            component_type: Some(component_type),
        }
    }

    pub fn component(self) -> ComponentIdentifier {
        self.descriptor().component
    }
}

impl Field {
    /// Display name, docstring and flags for the viewer's reflection.
    fn reflection_info(self) -> (&'static str, &'static str, ArchetypeFieldFlags) {
        let editable = ArchetypeFieldFlags::UI_EDITABLE;
        match self {
            Self::Codec => (
                "Codec",
                "The codec of the samples: AV1 only.",
                ArchetypeFieldFlags::REQUIRED,
            ),
            Self::Sample => (
                "Sample",
                "One AV1 temporal unit per frame, no B-frames.",
                ArchetypeFieldFlags::empty(),
            ),
            Self::Meter => (
                "Meter",
                "Decoded units per meter: `1000 / u` for codes in units of `u` millimetres.",
                editable,
            ),
            Self::Colormap => ("Colormap", "Colormap of the depth.", editable),
            Self::DepthRange => (
                "Depth range",
                "Visible range in decoded units; by default the stream's full code range.",
                editable,
            ),
            Self::PointFillRatio => (
                "Point fill ratio",
                "3D point radius as a fraction of the projected pixel size.",
                editable,
            ),
            Self::MagnificationFilter => (
                "Magnification filter",
                "Filter of the 2D image when zoomed in, as for `DepthImage` (default: nearest).",
                editable,
            ),
            Self::ColorReference => (
                "Color reference",
                "Entity whose `VideoStream` is registered to the depth: the 3D cloud takes its colours from that frame.",
                ArchetypeFieldFlags::empty(),
            ),
        }
    }
}

/// `DepthVideoStream` for the viewer's reflection (`App::add_archetype_reflection`), as a built-in archetype has: the
/// selection panel then resolves its fields, shows each fallback and offers the editors of the editable ones.
pub fn reflection() -> (ArchetypeName, ArchetypeReflection) {
    let fields = Field::ALL
        .map(|field| {
            let (name, component_type) = field.name_and_type();
            let (display_name, docstring_md, flags) = field.reflection_info();
            ArchetypeFieldReflection {
                name,
                display_name,
                component_type,
                docstring_md,
                flags,
            }
        })
        .to_vec();
    (
        ArchetypeName::from(ARCHETYPE),
        ArchetypeReflection {
            display_name: "Depth video stream",
            deprecation_summary: None,
            scope: None,
            fields,
        },
    )
}

pub fn all_components() -> Vec<ComponentDescriptor> {
    Field::ALL.map(Field::descriptor).to_vec()
}

/// Viewer default for `meter`: one unit is one millimetre.
pub const DEFAULT_METER: f32 = 1000.0;

/// Viewer default for `point_fill_ratio`: points as wide as a pixel.
pub const DEFAULT_POINT_FILL_RATIO: f32 = 1.0;

#[cfg(test)]
mod tests {
    use super::*;

    /// The Python helper and the prototype write `DepthVideoStream:<field>` under the full archetype name.
    #[test]
    fn descriptors_match_the_python_helper() {
        let codec = Field::Codec.descriptor();
        assert_eq!(codec.component.as_str(), "DepthVideoStream:codec");
        assert_eq!(codec.archetype.unwrap().as_str(), ARCHETYPE);
        assert_eq!(codec.component_type, Some(components::VideoCodec::name()));
        assert_eq!(
            Field::PointFillRatio.descriptor().component_type,
            Some(components::FillRatio::name())
        );
        assert_eq!(
            Field::PointFillRatio.component().as_str(),
            "DepthVideoStream:point_fill_ratio"
        );
    }
}

#[cfg(test)]
mod reflection_tests {
    use super::*;

    /// The reflection lists every field under the descriptors the visualizer queries; codec is required, and every
    /// optional field the panel can edit has a registered fallback (`visualizer::register_fallbacks`).
    #[test]
    fn reflection_matches_the_descriptors() {
        let (name, reflection) = reflection();
        assert_eq!(name.as_str(), ARCHETYPE);
        let described: Vec<_> = reflection
            .fields
            .iter()
            .map(|field| field.component_descriptor(name))
            .collect();
        assert_eq!(described, all_components());
        let required: Vec<_> = reflection.required_fields().map(|f| f.name).collect();
        assert_eq!(required, ["codec"]);
        let editable: Vec<_> = reflection
            .fields
            .iter()
            .filter(|f| f.is_ui_editable())
            .map(|f| f.name)
            .collect();
        assert_eq!(
            editable,
            [
                "meter",
                "colormap",
                "depth_range",
                "point_fill_ratio",
                "magnification_filter"
            ]
        );
    }
}
