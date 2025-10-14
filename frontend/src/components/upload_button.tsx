import React, { useRef, useState } from 'react'

const API_HOST = process.env.REACT_APP_API_HOST || 'http://localhost:3001/api'

const UploadButton: React.FC = () => {
  const inputRef = useRef<HTMLInputElement | null>(null)
  const [uploading, setUploading] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const [selectedFiles, setSelectedFiles] = useState<string[]>([])

  const handleClick = () => inputRef.current?.click()

  const handleFiles = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files
    if (!files || files.length === 0) return

    // show selected file names immediately
    const fileNames = Array.from(files).map(f => f.name)
    setSelectedFiles(fileNames)

    const form = new FormData()
    for (let i = 0; i < files.length; i++) {
      form.append('files', files[i])
    }

    setUploading(true)
    setMessage(null)

    try {
      const url = `${API_HOST}/upload`
      const res = await fetch(url, {
        method: 'POST',
        body: form,
      })

      if (!res.ok) {
        const text = await res.text()
        throw new Error(text || res.statusText || `HTTP ${res.status}`)
      }

      const json = await res.json()
      setMessage(json.message || 'Upload successful')
    } catch (err: any) {
      setMessage('Upload failed: ' + (err?.message || String(err)))
    } finally {
      setUploading(false)
      if (inputRef.current) inputRef.current.value = ''
    }
  }

  return (
    <div className="flex items-center gap-3">
      <button
        onClick={handleClick}
        disabled={uploading}
        className="bg-blue-100 text-blue-400 hover:bg-blue-400 hover:text-blue-100 px-3 py-1 rounded text-base font-bold"
        aria-label="Upload files"
        title="Upload files"
      >
        {uploading ? 'Uploading...' : 'Upload files'}
      </button>

      <input
        ref={inputRef}
        type="file"
        multiple
        accept=".pdf"
        onChange={handleFiles}
        className="hidden"
        aria-hidden
      />

      {/* Display selected file names */}
      {selectedFiles.length > 0 && (
        <span className="text-base text-dark-200">
          {selectedFiles.join(', ')}
        </span>
      )}
      
    </div>
  )
}

export default UploadButton
