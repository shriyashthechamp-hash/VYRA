import React from "react";
import { cn } from "../../design-system/utils";

export interface TabItem {
  id: string;
  label: string;
  badge?: string | number;
  icon?: React.ReactNode;
}

export interface TabsProps {
  tabs: TabItem[];
  activeTab: string;
  onChange: (id: string) => void;
  className?: string;
}

export const Tabs: React.FC<TabsProps> = ({ tabs, activeTab, onChange, className }) => {
  return (
    <div className={cn("flex items-center gap-1 border-b border-earth-700/80 overflow-x-auto", className)}>
      {tabs.map((tab) => {
        const isActive = tab.id === activeTab;
        return (
          <button
            key={tab.id}
            onClick={() => onChange(tab.id)}
            className={cn(
              "flex items-center gap-2 px-4 py-2.5 font-mono text-2xs uppercase tracking-wider font-semibold transition-all duration-150 border-b-2 -mb-[2px] whitespace-nowrap cursor-pointer",
              isActive
                ? "text-sand-50 border-terracotta bg-earth-800/40"
                : "text-sand-400 border-transparent hover:text-sand-200 hover:border-earth-600"
            )}
          >
            {tab.icon && <span className="shrink-0">{tab.icon}</span>}
            <span>{tab.label}</span>
            {tab.badge !== undefined && (
              <span
                className={cn(
                  "px-1.5 py-0.2 rounded-none text-3xs font-mono font-bold",
                  isActive ? "bg-terracotta/20 text-terracotta-light" : "bg-earth-700 text-sand-300"
                )}
              >
                {tab.badge}
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
};
