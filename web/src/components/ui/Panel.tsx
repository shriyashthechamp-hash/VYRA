import React from "react";
import { cn } from "../../design-system/utils";

export interface PanelProps extends React.HTMLAttributes<HTMLDivElement> {
  stepIndex?: string;
  title?: string;
  subtitle?: string;
  headerRight?: React.ReactNode;
  noPadding?: boolean;
}

export const Panel: React.FC<PanelProps> = ({
  stepIndex,
  title,
  subtitle,
  headerRight,
  noPadding = false,
  children,
  className,
  ...props
}) => {
  return (
    <div
      className={cn(
        "relative bg-earth-900/80 backdrop-blur-md border border-earth-700/80 shadow-swiss-md transition-all duration-200",
        className
      )}
      {...props}
    >
      {(title || stepIndex || headerRight) && (
        <div className="flex items-center justify-between border-b border-earth-700/80 px-5 py-3.5 bg-earth-850/50">
          <div className="flex items-center gap-3">
            {stepIndex && (
              <span className="font-mono text-2xs font-bold text-terracotta bg-terracotta/10 px-2 py-0.5 border border-terracotta/30">
                {stepIndex}
              </span>
            )}
            <div>
              {title && <h3 className="font-sans text-xs font-bold uppercase tracking-wider text-sand-100">{title}</h3>}
              {subtitle && <p className="font-mono text-2xs text-sand-400 mt-0.5">{subtitle}</p>}
            </div>
          </div>
          {headerRight && <div className="flex items-center gap-2">{headerRight}</div>}
        </div>
      )}
      <div className={cn(!noPadding && "p-5")}>{children}</div>
    </div>
  );
};
