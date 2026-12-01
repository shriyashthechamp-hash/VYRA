import React from "react";
import { cn } from "../../design-system/utils";

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "secondary" | "outline" | "ghost" | "danger";
  size?: "sm" | "md" | "lg";
  icon?: React.ReactNode;
}

export const Button: React.FC<ButtonProps> = ({
  children,
  className,
  variant = "primary",
  size = "md",
  icon,
  disabled,
  ...props
}) => {
  const baseStyles = "inline-flex items-center justify-center font-mono font-medium tracking-wide uppercase transition-all duration-150 select-none focus:outline-none focus:ring-1 focus:ring-sand-300 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer";

  const sizeStyles = {
    sm: "text-2xs px-3 py-1.5 gap-1.5",
    md: "text-xs px-4 py-2 gap-2",
    lg: "text-xs px-6 py-3 gap-2.5 tracking-wider",
  };

  const variantStyles = {
    primary: "bg-terracotta text-sand-50 hover:bg-terracotta-light active:bg-terracotta-dark shadow-swiss-sm border border-terracotta-light/30",
    secondary: "bg-earth-800 text-sand-100 hover:bg-earth-700 active:bg-earth-900 border border-earth-600/60 shadow-swiss-sm",
    outline: "bg-transparent text-sand-200 border border-earth-600 hover:border-sand-400 hover:text-sand-50 active:bg-earth-850",
    ghost: "bg-transparent text-sand-300 hover:text-sand-100 hover:bg-earth-800/40 active:bg-earth-800",
    danger: "bg-status-error text-white hover:bg-red-600 active:bg-red-800 border border-red-400/30",
  };

  return (
    <button
      className={cn(baseStyles, sizeStyles[size], variantStyles[variant], className)}
      disabled={disabled}
      {...props}
    >
      {icon && <span className="inline-flex shrink-0">{icon}</span>}
      <span>{children}</span>
    </button>
  );
};
