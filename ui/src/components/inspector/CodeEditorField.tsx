import React, { useMemo } from "react"
import CodeMirror from "@uiw/react-codemirror"
import { json } from "@codemirror/lang-json"
import { python } from "@codemirror/lang-python"
import { oneDark } from "@codemirror/theme-one-dark"
import { useWorkbenchStore } from "../../store/useWorkbenchStore"

interface CodeEditorFieldProps {
  value: string
  onChange: (value: string) => void
  language?: "json" | "python" | "plain"
  height?: string
  readOnly?: boolean
}

export function CodeEditorField({
  value,
  onChange,
  language = "json",
  height = "140px",
  readOnly = false,
}: CodeEditorFieldProps) {
  const theme = useWorkbenchStore((s) => s.theme)

  const extensions = useMemo(() => {
    if (language === "json") return [json()]
    if (language === "python") return [python()]
    return []
  }, [language])

  return (
    <div className="rounded-md border border-line overflow-hidden text-xs font-mono bg-canvas">
      <CodeMirror
        value={value}
        height={height}
        theme={theme === "dark" ? oneDark : "light"}
        extensions={extensions}
        readOnly={readOnly}
        onChange={onChange}
        basicSetup={{
          lineNumbers: true,
          foldGutter: false,
          highlightActiveLine: !readOnly,
          autocompletion: false,
        }}
      />
    </div>
  )
}
