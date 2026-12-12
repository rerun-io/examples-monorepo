//! `DepthVideoStream`: depth carried in the luma plane of a video stream.
//!
//! Out-of-tree scaffolding: a custom archetype made of built-in component types, deleted once `DepthVideoStream`
//! ships in Rerun. Its descriptors are those of the in-tree prototype (`rerun.archetypes.DepthVideoStream`), so a
//! recording works in both viewers. The Python helper in `depth_video_viewer/log.py` writes them with the stock SDK.
//!
//! All fields except `sample` are typically logged statically once per entity; `sample` is logged once per frame,
//! as for `VideoStream`:
//! - `codec` (required): AV1 (native and web) or H.265 (native `FFmpeg`);
//! - `sample`: one AV1 temporal unit or H.265 Annex B access unit per frame, no B-frames;
//! - `meter`: linear codes per meter, `1000 / u` for codes in units of `u` millimetres (default 1000);
//! - `use_log` (`Bool`): the codes are log codes (`crate::codes`) over `depth_min` to `depth_max` (`Scalar`, metres);
//!   `meter` is then unused. Without `use_log` and `shift` the codes use `meter`;
//! - `shift` (metres): `LeRobot` uses the full code range, linearly or in ln(depth + shift);
//! - `colormap` (default: Rerun's depth colormap);
//! - `depth_range`: visible range in decoded units: codes for linear codes (default `[0, 2^bit_depth - 1]`), metres
//!   for log or `LeRobot` codes (default `[depth_min, depth_max]`);
//! - `point_fill_ratio`: 3D point radius as a fraction of the projected pixel size;
//! - `magnification_filter`: the 2D image's filter when zoomed in, as for `DepthImage` (default nearest);
//! - `color_reference`: an entity whose `VideoStream` is registered to the depth pixel grid; the 3D cloud takes its
//!   colours from that frame instead of the colormap (Rerun's `VideoFrameReference::video_reference` idiom).
//!
//! Each optional field has a viewer fallback (`register_fallbacks`), so the selection panel shows the value in effect.
//! `color_reference` is edited with a dropdown of the recording's video streams and "Colormap" (`color_reference_ui`).

use re_viewer::external::re_sdk_types::{
    ArchetypeName, Component as _, ComponentDescriptor, ComponentIdentifier, components,
    reflection::{ArchetypeFieldFlags, ArchetypeFieldReflection, ArchetypeReflection},
};

/// The archetype name the descriptors carry.
pub const ARCHETYPE: &str = "rerun.archetypes.DepthVideoStream";

#[derive(Clone, Copy)]
pub enum Field {
    Codec,
    Sample,
    Meter,
    UseLog,
    DepthMin,
    DepthMax,
    Shift,
    Colormap,
    DepthRange,
    PointFillRatio,
    MagnificationFilter,
    ColorReference,
}

impl Field {
    const ALL: [Self; 12] = [
        Self::Codec,
        Self::Sample,
        Self::Meter,
        Self::UseLog,
        Self::DepthMin,
        Self::DepthMax,
        Self::Shift,
        Self::Colormap,
        Self::DepthRange,
        Self::PointFillRatio,
        Self::MagnificationFilter,
        Self::ColorReference,
    ];

    /// Everything the viewer knows about the field: name, component type, display name, docstring and flags, as Rerun's
    /// reflection of a built-in archetype holds it. The descriptor is derived from it.
    fn reflection(self) -> ArchetypeFieldReflection {
        let editable = ArchetypeFieldFlags::UI_EDITABLE;
        let (name, component_type, display_name, docstring_md, flags) = match self {
            Self::Codec => (
                "codec",
                components::VideoCodec::name(),
                "Codec",
                "The codec of the samples: AV1 or H.265 (native only).",
                ArchetypeFieldFlags::REQUIRED,
            ),
            Self::Sample => (
                "sample",
                components::VideoSample::name(),
                "Sample",
                "One AV1 temporal unit or H.265 Annex B access unit per frame, no B-frames.",
                ArchetypeFieldFlags::empty(),
            ),
            Self::Meter => (
                "meter",
                components::DepthMeter::name(),
                "Meter",
                "Linear codes per meter: `1000 / u` for codes in units of `u` millimetres.",
                editable,
            ),
            Self::UseLog => (
                "use_log",
                components::Bool::name(),
                "Use log",
                "Whether the codes are logarithmic over `depth_min`..`depth_max` (metres).",
                ArchetypeFieldFlags::empty(),
            ),
            Self::DepthMin => (
                "depth_min",
                components::Scalar::name(),
                "Depth min",
                "Minimum depth in metres for log or `LeRobot` codes.",
                ArchetypeFieldFlags::empty(),
            ),
            Self::DepthMax => (
                "depth_max",
                components::Scalar::name(),
                "Depth max",
                "Maximum depth in metres for log or `LeRobot` codes.",
                ArchetypeFieldFlags::empty(),
            ),
            Self::Shift => (
                "shift",
                components::Scalar::name(),
                "Shift",
                "LeRobot offset in metres before taking the log. When present, code zero means depth_min.",
                ArchetypeFieldFlags::empty(),
            ),
            Self::Colormap => (
                "colormap",
                components::Colormap::name(),
                "Colormap",
                "Colormap of the depth.",
                editable,
            ),
            Self::DepthRange => (
                "depth_range",
                components::ValueRange::name(),
                "Depth range",
                "Visible range in decoded units; by default the stream's full code range.",
                editable,
            ),
            Self::PointFillRatio => (
                "point_fill_ratio",
                components::FillRatio::name(),
                "Point fill ratio",
                "3D point radius as a fraction of the projected pixel size.",
                editable,
            ),
            Self::MagnificationFilter => (
                "magnification_filter",
                components::MagnificationFilter::name(),
                "Magnification filter",
                "Filter of the 2D image when zoomed in, as for `DepthImage` (default: nearest).",
                editable,
            ),
            Self::ColorReference => (
                "color_reference",
                components::EntityPath::name(),
                "Color reference",
                "Entity whose `VideoStream` is registered to the depth: the 3D cloud takes its colours from that frame. \
                 Empty: the colormap.",
                editable,
            ),
        };
        ArchetypeFieldReflection {
            name,
            display_name,
            component_type,
            docstring_md,
            flags,
        }
    }

    pub fn descriptor(self) -> ComponentDescriptor {
        self.reflection()
            .component_descriptor(ArchetypeName::from(ARCHETYPE))
    }

    pub fn component(self) -> ComponentIdentifier {
        self.descriptor().component
    }
}

/// `DepthVideoStream` for the viewer's reflection (`App::add_archetype_reflection`), as a built-in archetype has: the
/// selection panel then resolves its fields, shows each fallback and offers the editors of the editable ones.
pub fn reflection() -> (ArchetypeName, ArchetypeReflection) {
    (
        ArchetypeName::from(ARCHETYPE),
        ArchetypeReflection {
            display_name: "Depth video stream",
            deprecation_summary: None,
            scope: None,
            fields: Field::ALL.map(Field::reflection).to_vec(),
        },
    )
}

pub fn all_components() -> Vec<ComponentDescriptor> {
    Field::ALL.map(Field::descriptor).to_vec()
}

/// Viewer default for `meter`: one unit is one millimetre.
pub const DEFAULT_METER: f32 = 1000.0;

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
        assert!(described.contains(&Field::Shift.descriptor()));
        assert_eq!(
            Field::Shift.descriptor().component_type,
            Some(components::Scalar::name())
        );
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
                "magnification_filter",
                "color_reference"
            ]
        );
    }
}
