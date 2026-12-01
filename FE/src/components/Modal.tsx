import { useEffect, useRef, type ReactNode } from 'react'
import { Icon } from './Icon'

/** Use native dialogs for focus trapping, Escape dismissal, and focus restoration. */
export function Modal({
  title,
  onClose,
  children,
  className = '',
  open = true,
}: {
  title: string
  onClose: () => void
  children: ReactNode
  className?: string
  open?: boolean
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const dialog = ref.current!
    if (open && !dialog.open) dialog.showModal()
    else if (!open && dialog.open) dialog.close()
    return () => dialog.close()
  }, [open])
  return (
    <dialog
      ref={ref}
      className={`modal ${className}`}
      aria-label={title}
      onCancel={onClose}
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose()
      }}
    >
      <div className="modal-heading">
        <h2>{title}</h2>
        <button
          className="icon-button"
          aria-label={`Close ${title.toLowerCase()}`}
          onClick={onClose}
        >
          <Icon name="close" />
        </button>
      </div>
      {children}
    </dialog>
  )
}
