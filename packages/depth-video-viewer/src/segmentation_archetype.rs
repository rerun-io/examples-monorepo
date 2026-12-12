use re_viewer::external::re_sdk_types::{
    Archetype as _, ArchetypeName, ComponentDescriptor, ComponentIdentifier,
    archetypes::{EncodedImage, VideoStream},
    reflection::{ArchetypeReflection, reflection},
};

#[derive(Clone, Copy)]
pub enum Mask {
    Png,
    Video,
}

impl Mask {
    pub const ALL: [Self; 2] = [Self::Png, Self::Video];

    pub fn name(self) -> ArchetypeName {
        match self {
            Self::Png => "rerun.archetypes.EncodedSegmentationImage",
            Self::Video => "rerun.archetypes.SegmentationVideoStream",
        }
        .into()
    }

    pub fn component(self, field: &str) -> ComponentIdentifier {
        ComponentIdentifier::from_archetype_field(self.name(), field)
    }

    pub fn reflection(self) -> ArchetypeReflection {
        // Inherit the SDK's wire types and field flags, especially VideoStream's required codec.
        let (base, display_name) = match self {
            Self::Png => (EncodedImage::name(), "Encoded segmentation image"),
            Self::Video => (VideoStream::name(), "Segmentation video stream"),
        };
        let mut schema = reflection().archetypes[&base].clone();
        schema.display_name = display_name;
        schema.fields.retain_mut(|field| {
            field.docstring_md = match field.name {
                "blob" => "A grayscale or indexed PNG containing class IDs.",
                "media_type" => "The PNG media type (`image/png`).",
                "codec" => "The codec of the lossless class ID stream.",
                "sample" => "One lossless 8-bit frame in decode order.",
                "opacity" => "Opacity of the segmentation overlay.",
                "draw_order" => field.docstring_md,
                _ => return false,
            };
            true
        });
        schema
    }

    pub fn descriptors(self) -> Vec<ComponentDescriptor> {
        self.reflection()
            .fields
            .iter()
            .map(|f| f.component_descriptor(self.name()))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Using stock field identifiers would route the mask to a color visualizer.
    #[test]
    fn mask_fields_keep_the_stock_types_but_have_distinct_identifiers() {
        for (mask, required, payload) in [
            (
                Mask::Png,
                EncodedImage::descriptor_blob(),
                "EncodedSegmentationImage:blob",
            ),
            (
                Mask::Video,
                VideoStream::descriptor_codec(),
                "SegmentationVideoStream:codec",
            ),
        ] {
            let schema = mask.reflection();
            let fields = schema.required_fields().collect::<Vec<_>>();
            assert_eq!(fields.len(), 1);
            assert_eq!(fields[0].component(mask.name()).as_str(), payload);
            assert_eq!(Some(fields[0].component_type), required.component_type);
            assert_eq!(schema.fields.len(), 4);
        }
        assert_eq!(
            Mask::Video.component("sample").as_str(),
            "SegmentationVideoStream:sample"
        );
    }
}
