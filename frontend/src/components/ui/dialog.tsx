import * as Dialog from "@radix-ui/react-dialog";
import type { ComponentProps } from "react";
import { X } from "lucide-react";
import { cn } from "@/lib/utils";
import { Button } from "./button";

export { Root as Dialog, Title as DialogTitle, Description as DialogDescription } from "@radix-ui/react-dialog";

export function DialogContent({ className, children, ...props }: ComponentProps<typeof Dialog.Content>) {
  return (
    <Dialog.Portal>
      <Dialog.Overlay className="dialog-overlay" />
      <Dialog.Content className={cn("dialog-content", className)} {...props}>
        <Dialog.Close asChild>
          <Button variant="ghost" size="icon" className="dialog-close" aria-label="Close dialog"><X size={18} /></Button>
        </Dialog.Close>
        {children}
      </Dialog.Content>
    </Dialog.Portal>
  );
}
