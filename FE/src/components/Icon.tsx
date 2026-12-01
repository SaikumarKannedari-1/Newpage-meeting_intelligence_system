type Name =
  | 'library'
  | 'upload'
  | 'arrow'
  | 'close'
  | 'search'
  | 'message'
  | 'file'
  | 'chevron'
  | 'check'
  | 'evidence'
  | 'menu'
  | 'plus'
  | 'warning'
  | 'expand'
const paths: Record<Name, string> = {
  library: 'M5 4h14v16H5z M8 8h8 M8 12h8 M8 16h5',
  upload: 'M12 16V3 M7 8l5-5 5 5 M4 15v5h16v-5',
  arrow: 'M12 19V5 M6 11l6-6 6 6',
  close: 'M6 6l12 12 M18 6L6 18',
  search: 'M21 21l-5-5 M18 10a8 8 0 1 1-16 0 8 8 0 0 1 16 0',
  message: 'M4 4h16v12H9l-5 4z M8 8h8 M8 12h5',
  file: 'M14 3H5v18h14V8z M14 3v6h5 M8 13h8 M8 17h5',
  chevron: 'M9 5l7 7-7 7',
  check: 'M5 12l4 4L19 6',
  evidence: 'M4 4h7v16H4z M15 5h5 M15 10h5 M15 15h5 M15 20h5',
  menu: 'M4 6h16 M4 12h16 M4 18h16',
  plus: 'M12 5v14 M5 12h14',
  warning: 'M12 3L2 21h20z M12 9v5 M12 17v1',
  expand: 'M8 3H3v5 M16 3h5v5 M3 16v5h5 M21 16v5h-5',
}
/** Render consistent line icons using the app's text color. */
export function Icon({ name, size = 20 }: { name: Name; size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d={paths[name]} />
    </svg>
  )
}
