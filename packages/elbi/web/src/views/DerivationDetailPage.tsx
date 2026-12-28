import {
  AlertTriangle,
  ChevronDown,
  Download,
  FileCheck2,
  FileCode2,
  FileJson,
  NotebookPen,
} from "lucide-react"
import { useEffect, useState } from "react"
import { useNavigate, useParams } from "react-router-dom"
import { Streamdown } from "streamdown"
import {
  Scene,
  SceneBody,
  SceneHeader,
  ScenePanelLabel,
  SceneSection,
  SceneSkeleton,
} from "@/components/Scene"
import { Button } from "@/components/ui/button"
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu"
import { estimateText, VerdictBadge } from "@/components/VerdictBadge"

import {
  type CertifiedRun,
  certificatePdfUrl,
  certificateUrl,
  type DerivationCurrentOutput,
  type DerivationDetail,
  derivationExportUrl,
  derivationHtmlExportUrl,
  getDerivation,
  getDerivationCurrentOutput,
  getDerivationHistory,
} from "@/lib/chat"
import { notebookFromDerivation } from "@/lib/notebooks"

export function DerivationDetailPage() {
  const { name = "" } = useParams()
  const navigate = useNavigate()
  const [d, setD] = useState<DerivationDetail | null | "missing">(null)
  useEffect(() => {
    getDerivation(name).then((r) => setD(r ?? "missing"))
  }, [name])
  const current = useCurrentOutput(name)

  if (d === null) return <SceneSkeleton />

  if (d === "missing") {
    return (
      <Scene>
        <SceneHeader backTo="/derivations" backLabel="Derivations" title="Not found" />
        <SceneBody>
          <p className="text-sm text-text-secondary">
            There's no derivation named <span className="font-mono">{name}</span>.
          </p>
        </SceneBody>
      </Scene>
    )
  }

  // A project file's output is computed for this view; any other was saved earlier.
  const saved = d.origin !== "repo" && !!d.rendered
  const changed = saved && current?.status === "changed"

  return (
    <Scene>
      <SceneHeader
        backTo="/derivations"
        backLabel="Derivations"
        icon={<FileCheck2 className="size-5" />}
        mono
        title={d.name}
        description={d.question}
        badges={d.verdict && !changed && <VerdictBadge verdict={d.verdict} />}
        actions={
          <Button
            variant="outline"
            size="sm"
            onClick={() =>
              notebookFromDerivation(d.name).then((r) => navigate(`/notebooks/${r.id}`))
            }
          >
            <NotebookPen className="size-4" /> Open in notebook
          </Button>
        }
      />
      <SceneBody
        aside={
          <>
            {d.verdict && (
              <ScenePanelLabel label={changed ? "Verdict on the saved output" : "Verdict"}>
                <VerdictBadge verdict={d.verdict} />
              </ScenePanelLabel>
            )}
            {d.dataHash && (
              <ScenePanelLabel label="Data hash">
                <span className="font-mono text-xs break-all text-text-secondary">
                  {d.dataHash}
                </span>
              </ScenePanelLabel>
            )}
            {d.attestation && (
              <ScenePanelLabel label="Certificate">
                <div className="flex gap-2">
                  <Button variant="outline" size="sm" asChild>
                    <a
                      href={certificateUrl(d.name)}
                      download
                      aria-label="Download certificate as JSON"
                    >
                      JSON
                    </a>
                  </Button>
                  <Button variant="outline" size="sm" asChild>
                    <a
                      href={certificatePdfUrl(d.name)}
                      download
                      aria-label="Download certificate as PDF"
                    >
                      PDF
                    </a>
                  </Button>
                </div>
              </ScenePanelLabel>
            )}
            {/* Not gated on an attestation, unlike the certificate above: an
                uncertified derivation still exports, with a null certificate. */}
            <ScenePanelLabel label="Evidence">
              <DropdownMenu>
                <DropdownMenuTrigger asChild>
                  <Button variant="outline" size="sm">
                    <Download className="size-4" />
                    Export
                    <ChevronDown className="size-3.5 opacity-60" />
                  </Button>
                </DropdownMenuTrigger>
                <DropdownMenuContent align="start" className="w-72">
                  <DropdownMenuItem asChild>
                    <a
                      href={derivationExportUrl(d.name)}
                      download
                      aria-label="Export this derivation's record: source, claim, verdict, result history, and certificate"
                      className="items-start"
                    >
                      <FileJson className="mt-0.5 size-4" />
                      <span className="flex flex-col">
                        <span>Record (.json)</span>
                        <span className="text-xs text-text-tertiary">
                          Source, claim, verdict, result history, and certificate
                        </span>
                      </span>
                    </a>
                  </DropdownMenuItem>
                  <DropdownMenuItem asChild>
                    <a
                      href={derivationHtmlExportUrl(d.name)}
                      download
                      aria-label="Export this derivation page as an HTML page"
                      className="items-start"
                    >
                      <FileCode2 className="mt-0.5 size-4" />
                      <span className="flex flex-col">
                        <span>Page (.html)</span>
                        <span className="text-xs text-text-tertiary">
                          This whole page as a read-only snapshot anyone can open
                        </span>
                      </span>
                    </a>
                  </DropdownMenuItem>
                </DropdownMenuContent>
              </DropdownMenu>
            </ScenePanelLabel>
          </>
        }
      >
        {saved && <SavedOutputNote current={current} savedAt={d.createdAt} />}

        {changed && (
          <SceneSection title="Current output">
            <div className="overflow-x-auto rounded-lg border border-border bg-card p-4">
              <Streamdown>{current.rendered ?? ""}</Streamdown>
            </div>
          </SceneSection>
        )}

        {d.assumptions.length > 0 && (
          <div className="rounded-lg border border-[var(--caution)]/25 bg-caution-tint px-3.5 py-3">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-caution">
              <AlertTriangle className="size-3.5" /> Sound under stated assumptions
            </div>
            <ul className="mt-2 space-y-1 text-sm text-foreground/90">
              {d.assumptions.map((a) => (
                <li key={a} className="flex gap-2">
                  <span className="text-caution">•</span>
                  {a}
                </li>
              ))}
            </ul>
          </div>
        )}

        {d.narrative && (
          <SceneSection title="Finding">
            <div className="prose-sm max-w-none text-sm leading-relaxed text-foreground">
              <Streamdown>{d.narrative}</Streamdown>
            </div>
          </SceneSection>
        )}

        {d.rendered && (
          // Only a sound verdict earns the word "verified": a derivation with no claim is
          // never oracle-gated, so calling its output verified would assert a check that
          // never ran.
          <SceneSection
            title={changed ? "Saved output" : d.verdict === "sound" ? "Verified output" : "Output"}
          >
            <div className="overflow-x-auto rounded-lg border border-border bg-card p-4">
              <Streamdown>{d.rendered}</Streamdown>
            </div>
          </SceneSection>
        )}

        {d.attestation?.checks && d.attestation.checks.length > 0 && (
          <SceneSection
            title="Verification"
            description={`${d.attestation.checks.length} checks run by the oracle`}
          >
            <ul className="divide-y divide-border overflow-hidden rounded-lg border border-border bg-card">
              {d.attestation.checks.map((c) => (
                <li key={c.name} className="flex gap-2.5 px-3.5 py-2.5 text-sm">
                  <span
                    className={
                      c.verdict === "sound"
                        ? "text-verified"
                        : c.verdict === "unsound"
                          ? "text-danger"
                          : "text-text-tertiary"
                    }
                  >
                    {c.verdict === "sound" ? "✓" : c.verdict === "unsound" ? "✗" : "◦"}
                  </span>
                  <span className="min-w-0">
                    <span className="font-medium text-foreground">{c.name}</span>
                    <span className="text-text-secondary">: {c.detail}</span>
                  </span>
                </li>
              ))}
            </ul>
          </SceneSection>
        )}

        <HistorySection name={d.name} />

        {d.claim && Object.keys(d.claim).length > 0 && (
          // A claim with no verdict has no badge beside it, so the note keeps it from reading as
          // confirmed.
          <SceneSection
            title="Claim"
            description={d.verdict ? undefined : "Not checked by the oracle."}
          >
            <pre className="overflow-x-auto rounded-lg border border-border bg-surface-secondary p-3 font-mono text-xs text-foreground">
              {JSON.stringify(d.claim, null, 2)}
            </pre>
          </SceneSection>
        )}

        {d.source && (
          <SceneSection title="Source">
            <pre className="overflow-x-auto rounded-lg border border-border bg-surface-secondary p-3 font-mono text-xs text-foreground">
              {d.source}
            </pre>
          </SceneSection>
        )}
      </SceneBody>
    </Scene>
  )
}

// What the derivation returns on today's data. Null until the answer arrives, which for a slow
// derivation whose data changed takes as long as running it again.
function useCurrentOutput(name: string): DerivationCurrentOutput | null {
  const [current, setCurrent] = useState<DerivationCurrentOutput | null>(null)
  useEffect(() => {
    let left = false
    setCurrent(null)
    getDerivationCurrentOutput(name).then((r) => {
      if (!left) setCurrent(r)
    })
    return () => {
      left = true
    }
  }, [name])
  return current
}

// Says when the output on the page was saved, unless it is known to be current.
function SavedOutputNote({
  current,
  savedAt,
}: {
  current: DerivationCurrentOutput | null
  savedAt: string
}) {
  if (current?.status === "current") return null
  const date = new Date(savedAt).toLocaleDateString()
  if (current === null) {
    return (
      <p role="status" className="text-sm text-text-secondary">
        Saved on {date}. Checking whether it is still current…
      </p>
    )
  }
  return (
    <div
      role="status"
      className="flex gap-2 rounded-lg border border-[var(--caution)]/25 bg-caution-tint px-3.5 py-3 text-sm text-foreground/90"
    >
      <AlertTriangle className="mt-0.5 size-3.5 shrink-0 text-caution" />
      {current.status === "changed"
        ? `The result has changed since this was saved on ${date}. The finding, verdict and checks on this page are about the saved output.`
        : `This was saved on ${date}. elbi could not check whether it is still current.`}
    </div>
  )
}

// The derivation's certified results over time, newest first. Each row is a distinct
// verified version; every estimate shown is the oracle's certified value. When a version's
// `changed` set is non-empty, its tags name which inputs moved the number since the
// previous (next-older) version.
function HistorySection({ name }: { name: string }) {
  const [versions, setVersions] = useState<CertifiedRun[] | null>(null)
  useEffect(() => {
    getDerivationHistory(name).then(setVersions)
  }, [name])

  // Hold the section back until the history arrives, so it never flashes the empty state.
  if (versions === null || versions.length === 0) return null

  return (
    <SceneSection
      title="Result history"
      description={`${versions.length} version${versions.length === 1 ? "" : "s"}`}
    >
      <ul className="divide-y divide-border overflow-hidden rounded-lg border border-border bg-card">
        {versions.map((v) => (
          <li key={v.derivationVersion} className="px-3.5 py-3">
            <div className="flex items-center gap-3">
              <span className="shrink-0 font-mono text-xs text-text-secondary">
                {v.shortVersion}
              </span>
              <VerdictBadge verdict={v.verdict} />
              <span className="min-w-0 flex-1 truncate text-sm tabular-nums">
                {estimateText(v)}
              </span>
              <span className="shrink-0 text-xs text-text-tertiary tabular-nums">
                {new Date(v.createdAt).toLocaleDateString()}
              </span>
            </div>
            {v.changed.length > 0 ? (
              <div className="mt-1.5 flex flex-wrap gap-1">
                {v.changed.map((dim) => (
                  <span
                    key={dim}
                    className="rounded-full bg-muted px-2 py-0.5 text-2xs text-text-tertiary"
                  >
                    {changedLabel(dim)} changed
                  </span>
                ))}
              </div>
            ) : (
              <div className="mt-1.5 text-2xs text-text-tertiary/80">first certified version</div>
            )}
          </li>
        ))}
      </ul>
    </SceneSection>
  )
}

// A short human label for each input dimension the diff reports. Unknown dimensions fall
// back to their raw name rather than being dropped, so a new backend dimension still shows.
function changedLabel(dim: string): string {
  const labels: Record<string, string> = {
    data: "data",
    code: "code",
    controls: "controls",
    params: "params",
    claim: "claim",
  }
  return labels[dim] ?? dim
}
