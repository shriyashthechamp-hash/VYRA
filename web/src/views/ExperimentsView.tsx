import React from "react";
import { Database, FileText, CheckCircle2, AlertTriangle, ShieldCheck, ExternalLink } from "lucide-react";
import { Panel } from "../components/ui/Panel";
import { Badge } from "../components/ui/Badge";

export const ExperimentsView: React.FC = () => {
  return (
    <div className="space-y-6">
      {/* Corpus Registry Section */}
      <Panel
        stepIndex="01"
        title="Paralinguistic Dataset Registry & Audit Status"
        subtitle="Cryptographic verification and accessibility boundaries across speech corpora"
      >
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 font-mono text-2xs">
          {/* RAVDESS Card */}
          <div className="bg-earth-850 border border-earth-700/80 p-4 space-y-3">
            <div className="flex items-center justify-between">
              <span className="font-bold text-sm text-sand-50">RAVDESS</span>
              <Badge variant="success">IN-DOMAIN BASELINE</Badge>
            </div>
            <div className="space-y-1 text-3xs text-sand-400">
              <p><strong className="text-sand-200">Volume:</strong> 1,440 WAV files (~566 MB)</p>
              <p><strong className="text-sand-200">Speakers:</strong> 24 Actors (12 M / 12 F, Adult)</p>
              <p><strong className="text-sand-200">Taxonomy:</strong> 8 Acted Emotion Classes</p>
              <p><strong className="text-sand-200">Audio Format:</strong> 16 kHz Mono (Standardized)</p>
              <p><strong className="text-sand-200">License:</strong> CC-BY-NC-SA 4.0</p>
            </div>
            <p className="text-3xs text-sand-500 border-t border-earth-700 pt-2">
              Used for initial SSL representation probing and Layer 5 classifier training.
            </p>
          </div>

          {/* CREMA-D Card */}
          <div className="bg-earth-850 border border-earth-700/80 p-4 space-y-3">
            <div className="flex items-center justify-between">
              <span className="font-bold text-sm text-sand-50">CREMA-D</span>
              <Badge variant="inDistribution">VERIFIED (EXP-07B)</Badge>
            </div>
            <div className="space-y-1 text-3xs text-sand-400">
              <p><strong className="text-sand-200">Volume:</strong> 7,442 WAV files (592.1 MB)</p>
              <p><strong className="text-sand-200">Speakers:</strong> 91 Actors (48 M / 43 F, Multi-ethnic)</p>
              <p><strong className="text-sand-200">Taxonomy:</strong> 6 Acted Categories + Crowd Votes</p>
              <p><strong className="text-sand-200">Audio Format:</strong> 16 kHz Mono PCM_16</p>
              <p><strong className="text-sand-200">Integrity:</strong> 100% SHA-256 Git LFS match</p>
            </div>
            <p className="text-3xs text-sand-500 border-t border-earth-700 pt-2">
              Auxiliary cross-corpus benchmark. 3 conflicting duplicate pairs identified in EXP-07B.1 audit.
            </p>
          </div>

          {/* MSP-Conversation Card */}
          <div className="bg-earth-850 border border-earth-700/80 p-4 space-y-3">
            <div className="flex items-center justify-between">
              <span className="font-bold text-sm text-sand-50">MSP-Conversation</span>
              <Badge variant="warning">DUA IN PREPARATION</Badge>
            </div>
            <div className="space-y-1 text-3xs text-sand-400">
              <p><strong className="text-sand-200">Domain:</strong> Spontaneous Dyadic Conversations</p>
              <p><strong className="text-sand-200">Speakers:</strong> Multi-party Dyads</p>
              <p><strong className="text-sand-200">Affect Annotations:</strong> Continuous VAD (Valence, Arousal, Dominance)</p>
              <p><strong className="text-sand-200">Acquisition:</strong> Formal Academic EULA (UT Dallas)</p>
              <p><strong className="text-sand-200">Local Status:</strong> 0 files (Not downloaded)</p>
            </div>
            <p className="text-3xs text-sand-500 border-t border-earth-700 pt-2">
              Candidate primary naturalistic corpus for future EXP-07C continuous modeling.
            </p>
          </div>
        </div>
      </Panel>

      {/* Historical Experiments Table */}
      <Panel
        stepIndex="02"
        title="Research Experiment History & Scientific Lineage"
        subtitle="Chronological audit of milestones from EXP-01 through EXP-07B"
      >
        <div className="overflow-x-auto font-mono text-2xs">
          <table className="w-full text-left">
            <thead>
              <tr className="border-b border-earth-700 text-sand-500 uppercase tracking-wider">
                <th className="pb-2">Milestone</th>
                <th className="pb-2">Research Focus</th>
                <th className="pb-2">Key Finding / Metric</th>
                <th className="pb-2">Protocol Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-earth-800">
              <tr>
                <td className="py-2.5 text-sand-200 font-bold">EXP-01</td>
                <td className="py-2.5 text-sand-300">Handcrafted Acoustic Baseline (98D)</td>
                <td className="py-2.5 text-sand-400">Random split leaked speaker voice; prompted EXP-02 retraction</td>
                <td className="py-2.5"><Badge variant="warning">SUPERSEDED</Badge></td>
              </tr>
              <tr>
                <td className="py-2.5 text-sand-200 font-bold">EXP-02-V2</td>
                <td className="py-2.5 text-sand-300">2×2 Factorial Content Invariance</td>
                <td className="py-2.5 text-sand-400">41.11% true accuracy on unseen words & unseen speakers</td>
                <td className="py-2.5"><Badge variant="success">VALIDATED</Badge></td>
              </tr>
              <tr>
                <td className="py-2.5 text-sand-200 font-bold">EXP-03</td>
                <td className="py-2.5 text-sand-300">WavLM Base Plus Frozen Representations</td>
                <td className="py-2.5 text-sand-400">Linear separability proved; +18.8% UAR over handcrafted</td>
                <td className="py-2.5"><Badge variant="success">VALIDATED</Badge></td>
              </tr>
              <tr>
                <td className="py-2.5 text-sand-200 font-bold">EXP-05</td>
                <td className="py-2.5 text-sand-300">Layerwise Transformer Probing (L0–L12)</td>
                <td className="py-2.5 text-sand-400">Layer 5 isolated as paralinguistic peak (76.89% UAR)</td>
                <td className="py-2.5"><Badge variant="success">FROZEN BASELINE</Badge></td>
              </tr>
              <tr>
                <td className="py-2.5 text-sand-200 font-bold">EXP-06D</td>
                <td className="py-2.5 text-sand-300">Independent Threshold Forensics</td>
                <td className="py-2.5 text-sand-400">Exposed Euclidean isotropic noise vulnerability (norm ~39.2)</td>
                <td className="py-2.5"><Badge variant="info">AUDIT REPORT</Badge></td>
              </tr>
              <tr>
                <td className="py-2.5 text-sand-200 font-bold">EXP-06E</td>
                <td className="py-2.5 text-sand-300">Cosine OOD Geometry & Pre-Gate</td>
                <td className="py-2.5 text-sand-400">93.13% in-domain acceptance, 0.00% noise false acceptance</td>
                <td className="py-2.5"><Badge variant="success">RECOMMENDED</Badge></td>
              </tr>
              <tr>
                <td className="py-2.5 text-sand-200 font-bold">EXP-06F</td>
                <td className="py-2.5 text-sand-300">Production Integration & Regression Gate</td>
                <td className="py-2.5 text-sand-400">All 24 regression tests passed; baseline frozen in models/</td>
                <td className="py-2.5"><Badge variant="success">PRODUCTION</Badge></td>
              </tr>
              <tr>
                <td className="py-2.5 text-sand-200 font-bold">EXP-07B</td>
                <td className="py-2.5 text-sand-300">CREMA-D Recovery & Unified Interface</td>
                <td className="py-2.5 text-sand-400">7,442 WAV files verified (100% SHA-256 match); unified schema built</td>
                <td className="py-2.5"><Badge variant="success">CERTIFIED</Badge></td>
              </tr>
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
};
