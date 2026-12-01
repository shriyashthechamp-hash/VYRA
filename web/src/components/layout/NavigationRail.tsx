import React from "react";
import { 
  Activity, 
  Mic, 
  Cpu, 
  Database, 
  Settings, 
  ShieldAlert,
  Sliders
} from "lucide-react";
import { cn } from "../../design-system/utils";

export type ViewId = 
  | "overview" 
  | "audio-intelligence" 
  | "live-analysis" 
  | "model-intelligence" 
  | "experiments" 
  | "settings";

interface NavItem {
  id: ViewId;
  label: string;
  shortCode: string;
  icon: React.ReactNode;
}

const NAV_ITEMS: NavItem[] = [
  { id: "overview", label: "Overview", shortCode: "01", icon: <Activity className="w-4 h-4" /> },
  { id: "audio-intelligence", label: "Audio Intelligence", shortCode: "02", icon: <Sliders className="w-4 h-4" /> },
  { id: "live-analysis", label: "Live Telemetry", shortCode: "03", icon: <Mic className="w-4 h-4" /> },
  { id: "model-intelligence", label: "Model Intelligence", shortCode: "04", icon: <Cpu className="w-4 h-4" /> },
  { id: "experiments", label: "Datasets & Provenance", shortCode: "05", icon: <Database className="w-4 h-4" /> },
  { id: "settings", label: "System & Diagnostics", shortCode: "06", icon: <Settings className="w-4 h-4" /> },
];

export interface NavigationRailProps {
  activeView: ViewId;
  onViewChange: (view: ViewId) => void;
  backendHealthy: boolean;
  onReturnHome?: () => void;
}

export const NavigationRail: React.FC<NavigationRailProps> = ({
  activeView,
  onViewChange,
  backendHealthy,
  onReturnHome,
}) => {
  return (
    <aside className="hidden md:flex flex-col w-64 bg-earth-950 border-r border-earth-700/80 justify-between shrink-0 select-none z-20">
      {/* Brand Header */}
      <div>
        <button 
          onClick={onReturnHome}
          title="Return to Introduction"
          className="w-full text-left h-16 px-5 border-b border-earth-700/80 flex items-center gap-3 hover:bg-earth-900/60 transition-colors cursor-pointer"
        >
          <div className="w-8 h-8 bg-terracotta flex items-center justify-center border border-terracotta-light/40 shadow-swiss-sm">
            <span className="font-mono font-bold text-xs text-sand-50 tracking-tighter">V</span>
          </div>
          <div>
            <div className="flex items-center gap-1.5">
              <span className="font-mono text-xs font-bold uppercase tracking-widest text-sand-50">VYRA</span>
              <span className="font-mono text-3xs text-terracotta font-semibold px-1 py-0.2 bg-terracotta/10 border border-terracotta/30">v0.7.2</span>
            </div>
            <p className="font-mono text-3xs text-sand-400 uppercase tracking-wider">Paralinguistic Engine</p>
          </div>
        </button>

        {/* Navigation Items */}
        <nav className="p-3 space-y-1">
          <div className="px-3 py-2">
            <span className="font-mono text-3xs uppercase tracking-widest text-sand-500 font-semibold">
              Workspaces
            </span>
          </div>
          {NAV_ITEMS.map((item) => {
            const isActive = activeView === item.id;
            return (
              <button
                key={item.id}
                onClick={() => onViewChange(item.id)}
                className={cn(
                  "w-full flex items-center justify-between px-3.5 py-2.5 font-mono text-xs transition-all duration-150 border-l-2 cursor-pointer group text-left",
                  isActive
                    ? "bg-earth-850 text-sand-50 border-terracotta font-semibold shadow-swiss-sm"
                    : "text-sand-400 border-transparent hover:text-sand-200 hover:bg-earth-900/60"
                )}
              >
                <div className="flex items-center gap-3">
                  <span className={cn("transition-colors", isActive ? "text-terracotta" : "text-sand-500 group-hover:text-sand-300")}>
                    {item.icon}
                  </span>
                  <span className="tracking-wide text-2xs uppercase">{item.label}</span>
                </div>
                <span className={cn("font-mono text-3xs", isActive ? "text-terracotta font-bold" : "text-sand-600")}>
                  {item.shortCode}
                </span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Safety & Backend Status Footer */}
      <div className="p-4 border-t border-earth-700/80 bg-earth-900/40">
        <div className="p-3 bg-earth-850 border border-earth-700/70 mb-3">
          <div className="flex items-center gap-2 mb-1.5">
            <ShieldAlert className="w-3.5 h-3.5 text-mustard" />
            <span className="font-mono text-3xs uppercase tracking-wider font-bold text-mustard">
              Safety Guardrail
            </span>
          </div>
          <p className="font-mono text-3xs text-sand-400 leading-relaxed">
            Paralinguistic affect estimates vocal prosody only. Never equates vocal distress to deceit or dishonesty.
          </p>
        </div>

        <div className="flex items-center justify-between font-mono text-3xs text-sand-400 pt-1">
          <span>HOST API</span>
          <div className="flex items-center gap-1.5">
            <span className={cn("w-2 h-2 rounded-full inline-block", backendHealthy ? "bg-olive animate-pulse" : "bg-status-error")} />
            <span className={backendHealthy ? "text-olive-light" : "text-red-400 font-bold"}>
              {backendHealthy ? "ONLINE :8008" : "DISCONNECTED"}
            </span>
          </div>
        </div>
      </div>
    </aside>
  );
};
