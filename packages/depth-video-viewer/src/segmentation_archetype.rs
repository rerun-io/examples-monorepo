use re_viewer::external::re_sdk_types::{
    Archetype as _, ArchetypeName, ComponentDescriptor, ComponentIdentifier,
    archetypes::EncodedImage,
    reflection::{ArchetypeReflection, reflection},
};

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
        let mut schema = reflection().archetypes[&EncodedImage::name()].clone();
        schema.display_name = "Encoded segmentation image";
        schema.fields.retain_mut(|field| {
            field.docstring_md = match field.name {
                "blob" => "A grayscale or indexed PNG containing class IDs.",
                "media_type" => "The PNG media type (`image/png`).",
                "opacity" => "Opacity of the segmentation overlay.",
                "draw_order" => field.docstring_md,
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

    /// Using stock field identifiers would route the mask to a color visualizer.
    #[test]
    fn mask_fields_keep_the_stock_types_but_have_distinct_identifiers() {
        let schema = Mask::reflection();
        let fields = schema.required_fields().collect::<Vec<_>>();
        assert_eq!(fields.len(), 1);
        assert_eq!(
            fields[0].component(Mask::name()).as_str(),
            "EncodedSegmentationImage:blob"
        );
        assert_eq!(
            Some(fields[0].component_type),
            EncodedImage::descriptor_blob().component_type
        );
        assert_eq!(schema.fields.len(), 4);
    }
}
