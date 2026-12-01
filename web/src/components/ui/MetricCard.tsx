import React from "react";
import { cn } from "../../design-system/utils";

export interface MetricCardProps extends React.HTMLAttributes<HTMLDivElement> {
  label: string;
  value: React.ReactNode;
  unit?: string;
  subtext?: string;
  badge?: React.ReactNode;
  trend?: "up" | "down" | "neutral";
  highlight?: boolean;
}

export const MetricCard: React.FC<MetricCardProps> = ({
  label,
  value,
  unit,
  subtext,
  badge,
  highlight = false,
  className,
  ...props
}) => {
  return (
    <div
      className={cn(
        "bg-earth-850/60 border border-earth-700/60 p-4 transition-all duration-150 hover:border-earth-500",
        highlight && "border-terracotta/40 bg-earth-850/80 shadow-swiss-glow",
        className
      )}
      {...props}
    >
      <div className="flex items-center justify-between mb-2">
        <span className="font-mono text-2xs font-semibold uppercase tracking-wider text-sand-400">
          {label}
        </span>
        {badge}
      </div>
      <div className="flex items-baseline gap-1.5 my-1">
        <span className={cn("font-mono text-2xl font-bold tracking-tight text-sand-100", highlight && "text-terracotta-light")}>
          {value}
        </span>
        {unit && <span className="font-mono text-xs text-sand-400 font-medium">{unit}</span>}
      </div>
      {subtext && <p className="font-mono text-2xs text-sand-400 mt-1">{subtext}</p>}
    </div>
  );
};
