import React from "react";
import { cn } from "../../design-system/utils";
import { AbstentionTier } from "../../types/inference";

export interface BadgeProps extends React.HTMLAttributes<HTMLSpanElement> {
  variant?: AbstentionTier | "inDistribution" | "neutral" | "info" | "success" | "warning";
  pulse?: boolean;
}

export const Badge: React.FC<BadgeProps> = ({
  children,
  className,
  variant = "neutral",
  pulse = false,
  ...props
}) => {
  const getStyles = () => {
    switch (variant) {
      case "IN_DISTRIBUTION":
      case "inDistribution":
      case "success":
        return "bg-olive/15 text-olive-light border-olive/40";
      case "UNCERTAIN":
      case "warning":
        return "bg-mustard/15 text-mustard-light border-mustard/40";
      case "OUT_OF_DISTRIBUTION":
        return "bg-terracotta/15 text-terracotta-light border-terracotta/40";
      case "INVALID_AUDIO":
      case "NO_SPEECH_DETECTED":
        return "bg-status-error/15 text-red-400 border-status-error/40";
      case "info":
        return "bg-status-info/15 text-sky-300 border-status-info/40";
      case "neutral":
      default:
        return "bg-earth-800 text-sand-300 border-earth-600/70";
    }
  };

  const getDotColor = () => {
    switch (variant) {
      case "IN_DISTRIBUTION":
      case "inDistribution":
      case "success":
        return "bg-olive";
      case "UNCERTAIN":
      case "warning":
        return "bg-mustard";
      case "OUT_OF_DISTRIBUTION":
        return "bg-terracotta";
      case "INVALID_AUDIO":
      case "NO_SPEECH_DETECTED":
        return "bg-status-error";
      case "info":
        return "bg-status-info";
      default:
        return "bg-sand-400";
    }
  };

  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 px-2.5 py-0.5 font-mono text-2xs uppercase tracking-wider border rounded-none font-semibold select-none",
        getStyles(),
        className
      )}
      {...props}
    >
      <span className={cn("w-1.5 h-1.5 rounded-full inline-block shrink-0", getDotColor(), pulse && "animate-pulse")} />
      <span>{children}</span>
    </span>
  );
};
