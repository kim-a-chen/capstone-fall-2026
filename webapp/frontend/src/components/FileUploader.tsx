/**
 * FileUploader — drag-and-drop or click-to-select audio file input.
 *
 * Accepts audio/* files and calls onFile when a file is selected.
 * Provides clear accessible labels and keyboard support.
 */
import { useRef, useState } from "react";

interface Props {
  onFile: (file: File) => void;
  disabled?: boolean;
}

export function FileUploader({ onFile, disabled = false }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [isDragging, setIsDragging] = useState(false);

  function handleFiles(files: FileList | null) {
    if (!files || files.length === 0) return;
    const file = files[0];
    if (!file.type.startsWith("audio/")) {
      alert("Please upload an audio file (WAV, MP3, M4A, etc.).");
      return;
    }
    onFile(file);
  }

  return (
    <div
      role="button"
      tabIndex={disabled ? -1 : 0}
      aria-label="Upload audio file"
      aria-disabled={disabled}
      onClick={() => !disabled && inputRef.current?.click()}
      onKeyDown={(e) => {
        if (!disabled && (e.key === "Enter" || e.key === " ")) {
          inputRef.current?.click();
        }
      }}
      onDragOver={(e) => {
        e.preventDefault();
        if (!disabled) setIsDragging(true);
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setIsDragging(false);
        if (!disabled) handleFiles(e.dataTransfer.files);
      }}
      className={[
        "flex flex-col items-center justify-center gap-4 rounded-2xl border-2 border-dashed p-12 transition-colors cursor-pointer",
        isDragging
          ? "border-indigo-500 bg-indigo-50"
          : "border-gray-300 bg-gray-50 hover:border-indigo-400 hover:bg-indigo-50",
        disabled ? "opacity-50 cursor-not-allowed" : "",
      ].join(" ")}
    >
      {/* Mic icon */}
      <span className="text-6xl" aria-hidden="true">
        🎙️
      </span>

      <div className="text-center">
        <p className="text-lg font-semibold text-gray-700">
          Drop an audio file here
        </p>
        <p className="text-sm text-gray-500 mt-1">
          or click to browse &mdash; WAV, MP3, M4A or OGG; the first 30 seconds are used
        </p>
      </div>

      <input
        ref={inputRef}
        type="file"
        accept="audio/*"
        className="sr-only"
        aria-hidden="true"
        tabIndex={-1}
        onChange={(e) => handleFiles(e.target.files)}
        disabled={disabled}
      />
    </div>
  );
}
