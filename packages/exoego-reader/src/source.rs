//! Where a segment's chunks come from: a remote catalog (`GetRrdManifest` + `FetchChunks`) or local `.rrd`
//! file(s), behind one manifest-plus-fetch interface.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;
use std::str::FromStr as _;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use arrow::array::{RecordBatch, UInt32Array};
use arrow::compute::take_record_batch;
use re_chunk::{Chunk, ChunkId, ComponentIdentifier, EntityPath};
use re_chunk_index::{ChunkProvider, InMemoryChunkProvider, RrdManifest};
use re_log_encoding::{DecoderApp, RrdChunkProvider};
use re_log_msg::LogMsg;
use re_log_types::{StoreId, StoreKind};
use re_redap_client::{ConnectionClient, ConnectionRegistry, FetchedPayloads, RedapClient};
use tokio_stream::StreamExt as _;

/// `(first time, last time, rows, chunk)` of one temporal chunk.
pub type IndexedChunk = (i64, i64, u64, ChunkId);

pub enum Client {
    Registry(ConnectionClient),
    // 0.46's registry channel always loads the system's TLS roots, even for plain HTTP, and iOS exposes none.
    Plain(RedapClient<tonic::transport::Channel>),
}

macro_rules! on_client {
    ($client:expr, |$c:ident| $body:expr) => {
        match $client {
            Client::Registry($c) => $body,
            Client::Plain($c) => $body,
        }
    };
}

pub struct LocalRrd {
    manifest: Box<RrdManifest>,
    sources: Vec<Box<dyn ChunkProvider>>,
}

impl LocalRrd {
    pub async fn open(paths: &[PathBuf]) -> Result<Self> {
        let mut sources: Vec<Box<dyn ChunkProvider>> = Vec::with_capacity(paths.len());
        for path in paths {
            let file = File::open(path).with_context(|| format!("open RRD {}", path.display()))?;
            if let Some(footer) = re_log_encoding::read_rrd_footer(&file)
                .await
                .with_context(|| format!("read RRD footer {}", path.display()))?
            {
                let mut recs = footer
                    .manifests
                    .into_iter()
                    .filter(|(id, _)| id.is_recording());
                let Some((_, raw)) = recs.next() else {
                    bail!("{}: RRD footer contains no recording store", path.display());
                };
                ensure!(
                    recs.next().is_none(),
                    "{}: RRD footer contains multiple recording stores",
                    path.display()
                );
                let provider =
                    RrdChunkProvider::from_reader(file, path.display().to_string(), Arc::new(raw))
                        .with_context(|| format!("index RRD {}", path.display()))?;
                sources.push(Box::new(provider));
            } else {
                // Legacy footer-less RRD: decode via re_log_encoding and build an in-memory manifest.
                let mut chunks = BTreeMap::new();
                let mut store_id = None;
                for msg in DecoderApp::decode_lazy(BufReader::new(file)) {
                    let LogMsg::ArrowMsg(sid, arrow_msg) =
                        msg.with_context(|| format!("decode RRD {}", path.display()))?
                    else {
                        continue;
                    };
                    if !sid.is_recording() {
                        continue;
                    }
                    store_id.get_or_insert(sid);
                    let chunk = Chunk::from_arrow_msg(&arrow_msg)
                        .with_context(|| format!("decode chunk in {}", path.display()))?;
                    chunks.insert(chunk.id(), chunk);
                }
                let sid = store_id.unwrap_or_else(|| StoreId::random(StoreKind::Recording, "rrd"));
                let provider = InMemoryChunkProvider::new(&sid, chunks.into_values().map(Arc::new))
                    .with_context(|| format!("index legacy RRD {}", path.display()))?;
                sources.push(Box::new(provider));
            }
        }
        let manifest = if sources.len() == 1 {
            (**sources[0].manifest()).clone()
        } else {
            let refs: Vec<&RrdManifest> = sources.iter().map(|s| &**s.manifest()).collect();
            RrdManifest::merge(&refs).context("merge local RRD manifests")?
        };
        Ok(Self {
            manifest: Box::new(manifest),
            sources,
        })
    }
}

pub enum Segment {
    Remote {
        client: Client,
        manifest: Box<RrdManifest>,
    },
    Local(LocalRrd),
}

impl Segment {
    pub async fn open_local(paths: &[PathBuf]) -> Result<Self> {
        Ok(Self::Local(LocalRrd::open(paths).await?))
    }

    pub async fn open_remote(url: &str, dataset: &str, segment: &str) -> Result<Self> {
        let origin = re_uri::Origin::from_str(url)
            .with_context(|| format!("{url}: expected rerun+http(s)://host:port"))?;
        let mut client = if origin.scheme == re_uri::Scheme::RerunHttp {
            let channel = tonic::transport::Endpoint::new(origin.as_url())?
                .connect_timeout(std::time::Duration::from_secs(10))
                .connect()
                .await?;
            let service =
                re_protos::cloud::v1alpha1::rerun_cloud_service_client::RerunCloudServiceClient::new(
                    channel,
                )
                .max_decoding_message_size(re_redap_client::MAX_DECODING_MESSAGE_SIZE);
            Client::Plain(RedapClient::new(origin, service, None))
        } else {
            Client::Registry(
                ConnectionRegistry::new_without_stored_credentials()
                    .connection_handle(origin)
                    .client()
                    .await?,
            )
        };
        let raw = on_client!(&mut client, |c| {
            let entries = c
                .find_entries(re_protos::cloud::v1alpha1::EntryFilter {
                    name: Some(dataset.to_owned()),
                    ..Default::default()
                })
                .await?;
            let [entry] = entries.as_slice() else {
                bail!(
                    "{}: {} catalog entries have this name",
                    dataset,
                    entries.len()
                );
            };
            c.get_rrd_manifest(entry.id, segment.into())
                .await
                .with_context(|| format!("{dataset}/{segment}: segment index"))?
        });
        Ok(Self::Remote {
            client,
            manifest: Box::new(RrdManifest::try_new(&raw)?),
        })
    }

    pub fn manifest(&self) -> &RrdManifest {
        match self {
            Self::Remote { manifest, .. } => manifest,
            Self::Local(local) => &local.manifest,
        }
    }

    pub fn columns(&self) -> Vec<(String, String)> {
        let m = self.manifest();
        let mut columns: Vec<(String, String)> = m
            .static_map()
            .iter()
            .flat_map(|(e, cs)| cs.keys().map(move |c| (e.to_string(), c.to_string())))
            .chain(m.temporal_map().iter().flat_map(|(e, ts)| {
                ts.values()
                    .flat_map(move |cs| cs.keys().map(move |c| (e.to_string(), c.to_string())))
            }))
            .collect();
        columns.sort();
        columns.dedup();
        columns
    }

    pub fn static_chunks(&self, entities: &[String]) -> Vec<ChunkId> {
        let map = self.manifest().static_map();
        let mut ids: Vec<ChunkId> = entities
            .iter()
            .filter_map(|e| map.get(&EntityPath::from(e.as_str())))
            .flat_map(|components| components.values().copied())
            .collect();
        ids.sort();
        ids.dedup();
        ids
    }

    pub fn temporal_chunks(
        &self,
        entity: &str,
        timeline: &str,
        component: impl Into<ComponentIdentifier>,
    ) -> Vec<IndexedChunk> {
        let component = component.into();
        let Some(entries) = self
            .manifest()
            .temporal_map()
            .get(&EntityPath::from(entity))
            .and_then(|ts| ts.iter().find(|(t, _)| t.name().as_str() == timeline))
            .and_then(|(_, cs)| cs.get(&component))
        else {
            return Vec::new();
        };
        let mut chunks: Vec<IndexedChunk> = entries
            .iter()
            .map(|(id, e)| {
                (
                    e.time_range.min.as_i64(),
                    e.time_range.max.as_i64(),
                    e.num_rows,
                    *id,
                )
            })
            .collect();
        chunks.sort();
        chunks
    }

    pub fn temporal_ids_in(
        &self,
        queries: &[(&str, ComponentIdentifier)],
        timeline: &str,
        (low, high): (i64, i64),
    ) -> Vec<ChunkId> {
        let mut ids: Vec<ChunkId> = queries
            .iter()
            .flat_map(|&(entity, comp)| self.temporal_chunks(entity, timeline, comp))
            .filter(|(start, end, _, _)| *end >= low && *start <= high)
            .map(|(_, _, _, id)| id)
            .collect();
        ids.sort();
        ids.dedup();
        ids
    }

    pub fn entities_under(
        &self,
        prefix: &str,
        timeline: Option<&str>,
        components: &[ComponentIdentifier],
    ) -> Vec<String> {
        let under = |e: &EntityPath| {
            let s = e.to_string();
            (s == prefix || s.starts_with(&format!("{prefix}/"))).then_some(s)
        };
        let mut out: Vec<String> = match timeline {
            None => self
                .manifest()
                .static_map()
                .iter()
                .filter_map(|(e, cs)| {
                    components
                        .iter()
                        .any(|c| cs.contains_key(c))
                        .then(|| under(e))
                        .flatten()
                })
                .collect(),
            Some(tl) => self
                .manifest()
                .temporal_map()
                .iter()
                .filter_map(|(e, ts)| {
                    let has = ts
                        .iter()
                        .find(|(t, _)| t.name().as_str() == tl)
                        .is_some_and(|(_, cs)| components.iter().any(|c| cs.contains_key(c)));
                    has.then(|| under(e)).flatten()
                })
                .collect(),
        };
        out.sort();
        out.dedup();
        out
    }

    pub async fn fetch(
        &mut self,
        ids: &[ChunkId],
        mut consume: impl FnMut(Chunk) -> Result<()>,
    ) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        match self {
            Self::Remote { client, manifest } => {
                let rows: Vec<u32> = ids
                    .iter()
                    .map(|id| {
                        manifest
                            .chunk_row(*id)
                            .and_then(|row| u32::try_from(row).ok())
                            .context("chunk missing from the segment index")
                    })
                    .collect::<Result<_>>()?;
                let batch: RecordBatch =
                    take_record_batch(manifest.chunk_fetcher_rb(), &UInt32Array::from(rows))?;
                let response =
                    on_client!(client, |c| { c.fetch_segment_chunks_by_id(&batch).await? });
                let mut chunks = re_redap_client::fetch_chunks_response_to_chunks(
                    response,
                    FetchedPayloads::Shared,
                    None,
                );
                while let Some(part) = chunks.next().await {
                    for chunk in part? {
                        consume(chunk)?;
                    }
                }
            }
            Self::Local(local) => {
                for source in &local.sources {
                    let mine: Vec<ChunkId> = ids
                        .iter()
                        .copied()
                        .filter(|id| source.manifest().chunk_row(*id).is_some())
                        .collect();
                    if mine.is_empty() {
                        continue;
                    }
                    let loaded = source
                        .load_chunks(&mine)
                        .await
                        .map_err(|e| anyhow::anyhow!("read local RRD chunks: {e}"))?;
                    for chunk in loaded {
                        consume((*chunk).clone())?;
                    }
                }
            }
        }
        Ok(())
    }
}

pub fn chunk_span(chunks: &[IndexedChunk]) -> Option<(i64, u64)> {
    let rows: u64 = chunks.iter().map(|c| c.2).sum();
    Some((
        chunks.iter().map(|c| c.1).max()? - chunks.iter().map(|c| c.0).min()?,
        rows,
    ))
}
