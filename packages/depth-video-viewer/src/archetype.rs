use re_viewer::external::re_sdk_types::{
    ArchetypeName, Component as _, ComponentDescriptor, ComponentIdentifier, components,
    reflection::{ArchetypeFieldFlags as Flags, ArchetypeFieldReflection, ArchetypeReflection},
};

pub const ARCHETYPE: &str = "rerun.archetypes.DepthVideoStream";

// Derive descriptors and the selection panel from the same schema.
macro_rules! fields {
    ($($variant:ident, $name:literal, $ty:ident, $display:literal, $flags:expr, $doc:literal;)+) => {
        #[derive(Clone, Copy)]
        pub enum Field { $($variant,)+ }

        impl Field {
            pub const ALL: &'static [Self] = &[$(Self::$variant,)+];

            fn reflection(self) -> ArchetypeFieldReflection {
                match self {
                    $(Self::$variant => ArchetypeFieldReflection {
                        name: $name, display_name: $display, component_type: components::$ty::name(),
                        docstring_md: $doc, flags: $flags,
                    },)+
                }
            }
        }
    };
}

fields! {
    Codec, "codec", VideoCodec, "Codec", Flags::REQUIRED,
        "The codec of the samples: AV1 or H.265 (native only).";
    Sample, "sample", VideoSample, "Sample", Flags::empty(),
        "One AV1 temporal unit or H.265 Annex B access unit per frame, no B-frames.";
    Meter, "meter", DepthMeter, "Meter", Flags::UI_EDITABLE,
        "Linear codes per meter: `1000 / u` for codes in units of `u` millimetres.";
    UseLog, "use_log", Bool, "Use log", Flags::empty(),
        "Whether the codes are logarithmic over `depth_min`..`depth_max` (metres).";
    DepthMin, "depth_min", Scalar, "Depth min", Flags::empty(),
        "Minimum depth in metres for log or `LeRobot` codes.";
    DepthMax, "depth_max", Scalar, "Depth max", Flags::empty(),
        "Maximum depth in metres for log or `LeRobot` codes.";
    Shift, "shift", Scalar, "Shift", Flags::empty(),
        "LeRobot offset in metres before taking the log. When present, code zero means depth_min.";
    Colormap, "colormap", Colormap, "Colormap", Flags::UI_EDITABLE,
        "Colormap of the depth.";
    DepthRange, "depth_range", ValueRange, "Depth range", Flags::UI_EDITABLE,
        "Visible range in decoded units; by default the stream's full code range.";
    PointFillRatio, "point_fill_ratio", FillRatio, "Point fill ratio", Flags::UI_EDITABLE,
        "3D point radius as a fraction of the projected pixel size.";
    MagnificationFilter, "magnification_filter", MagnificationFilter, "Magnification filter", Flags::UI_EDITABLE,
        "Filter of the 2D image when zoomed in, as for `DepthImage` (default: nearest).";
    ColorReference, "color_reference", EntityPath, "Color reference", Flags::UI_EDITABLE,
        "Entity whose `VideoStream` is registered to the depth: the 3D cloud takes its colours from that frame. Empty: the colormap.";
}

impl Field {
    pub fn descriptor(self) -> ComponentDescriptor {
        self.reflection()
            .component_descriptor(ArchetypeName::from(ARCHETYPE))
    }

    pub fn component(self) -> ComponentIdentifier {
        self.descriptor().component
    }
}

pub fn reflection() -> (ArchetypeName, ArchetypeReflection) {
    (
        ArchetypeName::from(ARCHETYPE),
        ArchetypeReflection {
            display_name: "Depth video stream",
            deprecation_summary: None,
            scope: None,
            fields: Field::ALL.iter().copied().map(Field::reflection).collect(),
        },
    )
}

pub fn all_components() -> Vec<ComponentDescriptor> {
    Field::ALL.iter().copied().map(Field::descriptor).collect()
}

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
