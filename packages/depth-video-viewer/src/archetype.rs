use re_viewer::external::re_sdk_types::{
    Archetype as _, ArchetypeName, Component as _, ComponentDescriptor, ComponentIdentifier,
    archetypes::EncodedImage,
    components,
    reflection::{
        ArchetypeFieldFlags as Flags, ArchetypeFieldReflection, ArchetypeReflection,
        reflection as sdk_reflection,
    },
};

pub const ARCHETYPE: &str = "rerun.archetypes.DepthVideoStream";
pub const DEFAULT_METER: f32 = 1000.0;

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
    Codec, "codec", VideoCodec, "Codec", Flags::REQUIRED, "AV1 or H.265 (native only).";
    Sample, "sample", VideoSample, "Sample", Flags::empty(), "One AV1 temporal unit or H.265 Annex B access unit per frame, no B-frames.";
    Meter, "meter", DepthMeter, "Meter", Flags::UI_EDITABLE, "Linear codes per meter: `1000 / u` for `u` mm codes.";
    UseLog, "use_log", Bool, "Use log", Flags::empty(), "Logarithmic codes over `depth_min`..`depth_max` (m).";
    DepthMin, "depth_min", Scalar, "Depth min", Flags::empty(), "Minimum depth (m) for log or `LeRobot` codes.";
    DepthMax, "depth_max", Scalar, "Depth max", Flags::empty(), "Maximum depth (m) for log or `LeRobot` codes.";
    Shift, "shift", Scalar, "Shift", Flags::empty(), "LeRobot offset (m) before log; when set, code 0 means depth_min.";
    Colormap, "colormap", Colormap, "Colormap", Flags::UI_EDITABLE, "Depth colormap.";
    DepthRange, "depth_range", ValueRange, "Depth range", Flags::UI_EDITABLE, "Visible range in decoded units.";
    PointFillRatio, "point_fill_ratio", FillRatio, "Point fill ratio", Flags::UI_EDITABLE, "3D point radius as a fraction of projected pixel size.";
    MagnificationFilter, "magnification_filter", MagnificationFilter, "Magnification filter", Flags::UI_EDITABLE, "2D zoom filter (default: nearest).";
    ColorReference, "color_reference", EntityPath, "Color reference", Flags::UI_EDITABLE, "Registered colour `VideoStream` entity for the 3D cloud (empty = colormap).";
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

/// `EncodedSegmentationImage`: class IDs as a lossless PNG.
#[derive(Clone, Copy)]
pub struct Mask;

impl Mask {
    pub fn name() -> ArchetypeName {
        "rerun.archetypes.EncodedSegmentationImage".into()
    }

    pub fn component(field: &str) -> ComponentIdentifier {
        ComponentIdentifier::from_archetype_field(Self::name(), field)
    }

    pub fn reflection() -> ArchetypeReflection {
        // Inherit the SDK's wire types and field flags.
        let mut schema = sdk_reflection().archetypes[&EncodedImage::name()].clone();
        schema.display_name = "Encoded segmentation image";
        schema.fields.retain_mut(|f| {
            f.docstring_md = match f.name {
                "blob" => "A grayscale or indexed PNG containing class IDs.",
                "media_type" => "The PNG media type (`image/png`).",
                "opacity" => "Opacity of the segmentation overlay.",
                "draw_order" => f.docstring_md,
                _ => return false,
            };
            true
        });
        schema
    }

    pub fn descriptors() -> Vec<ComponentDescriptor> {
        Self::reflection()
            .fields
            .iter()
            .map(|f| f.component_descriptor(Self::name()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptors_and_reflection_match() {
        let (codec, fill) = (
            Field::Codec.descriptor(),
            Field::PointFillRatio.descriptor(),
        );
        assert_eq!(codec.component.as_str(), "DepthVideoStream:codec");
        assert_eq!(codec.archetype.unwrap().as_str(), ARCHETYPE);
        assert_eq!(codec.component_type, Some(components::VideoCodec::name()));
        assert_eq!(fill.component_type, Some(components::FillRatio::name()));
        assert_eq!(fill.component.as_str(), "DepthVideoStream:point_fill_ratio");

        let (name, refl) = reflection();
        assert_eq!(name.as_str(), ARCHETYPE);
        let described: Vec<_> = refl
            .fields
            .iter()
            .map(|f| f.component_descriptor(name))
            .collect();
        assert_eq!(described, all_components());
        assert!(described.contains(&Field::Shift.descriptor()));
        assert_eq!(
            Field::Shift.descriptor().component_type,
            Some(components::Scalar::name())
        );
        assert_eq!(
            refl.required_fields().map(|f| f.name).collect::<Vec<_>>(),
            ["codec"]
        );
        let editable: Vec<_> = refl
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

        let mask = Mask::reflection();
        let req: Vec<_> = mask.required_fields().collect();
        assert_eq!(req.len(), 1);
        assert_eq!(
            req[0].component(Mask::name()).as_str(),
            "EncodedSegmentationImage:blob"
        );
        assert_eq!(
            Some(req[0].component_type),
            EncodedImage::descriptor_blob().component_type
        );
        assert_eq!(mask.fields.len(), 4);
    }
}
