"""Keep small hosted file transfers on the active Streamlit session.

Vercel can route a separate /media or upload request to a worker that does
not own this session. Pass data over the existing socket and let the browser
save a Blob. No file contents are interpolated into JavaScript or markup.
"""

from __future__ import annotations

import os

import streamlit as st

MAX_BYTES = 2 * 1024 * 1024

_BUTTON_CSS = """
button, input::file-selector-button {
    background: white; color: #18222f; border: 1px solid #b9b3ac; border-radius: 8px;
    padding: .55rem .85rem; min-height: 40px; font: inherit; cursor: pointer;
}
button:hover, input::file-selector-button:hover { color: #99441e; border-color: #99441e; }
:focus-visible { outline: 2px solid #1f6e6c; outline-offset: 2px; }
input { max-width: 100%; font: inherit; }
"""

_DOWNLOAD_JS = """
export default function({parentElement, data}) {
    const button = parentElement.querySelector('button');
    button.textContent = data.label;
    button.onclick = () => {
        const blob = new Blob([data.text], {type: data.mime + ';charset=utf-8'});
        const link = document.createElement('a');
        link.download = data.filename;
        link.href = URL.createObjectURL(blob);
        link.click();
        setTimeout(() => URL.revokeObjectURL(link.href), 30000);
    };
}
"""

_UPLOAD_JS = """
export default function({parentElement, data, setStateValue}) {
    const input = parentElement.querySelector('input');
    const clear = parentElement.querySelector('button');
    clear.hidden = !input.files.length;
    clear.onclick = () => {
        input.value = '';
        clear.hidden = true;
        setStateValue('upload', null);
    };
    input.onchange = async () => {
        const file = input.files[0];
        clear.hidden = !file;
        if (!file) return setStateValue('upload', null);
        if (file.size > data.limit)
            return setStateValue('upload', {error: 'Choose a CSV file of at most 2 MB.'});
        try {
            const bytes = await file.arrayBuffer();
            const text = new TextDecoder('utf-8', {fatal: true}).decode(bytes);
            if (input.files[0] === file) setStateValue('upload', {text});
        } catch {
            setStateValue('upload', {error: 'Choose a readable UTF-8 CSV file.'});
        }
    };
}
"""


def download(label: str, text: str, filename: str, mime: str) -> None:
    """Offer a UTF-8 text download without a second HTTP request on Vercel."""
    if os.environ.get("HOTEL_BOOKING_HOSTED") != "1":
        st.download_button(
            label,
            text,
            file_name=filename,
            mime=mime,
            icon=":material/download:",
            on_click="ignore",
        )
        return
    render = st.components.v2.component(
        "workbench_download",
        html='<button type="button"></button>',
        css=_BUTTON_CSS,
        js=_DOWNLOAD_JS,
    )
    render(
        key=f"download_{filename}",
        data={"label": label, "text": text, "filename": filename, "mime": mime},
    )


def booking_csv(task: str) -> bytes | None:
    key = f"batch_{task}"
    if os.environ.get("HOTEL_BOOKING_HOSTED") != "1":
        uploaded = st.file_uploader("Booking CSV", type=["csv"], key=key, max_upload_size=2)
        return uploaded.getvalue() if uploaded is not None else None
    render = st.components.v2.component(
        "workbench_upload",
        html='<input type="file" accept=".csv,text/csv" aria-label="Booking CSV">'
        '<button type="button" hidden>Clear file</button>',
        css=_BUTTON_CSS,
        js=_UPLOAD_JS,
    )
    result = render(
        key=key,
        data={"limit": MAX_BYTES},
        default={"upload": None},
        on_upload_change=lambda: None,
    )
    upload = result.upload
    if not isinstance(upload, dict):
        return None
    if not isinstance(upload.get("text"), str):
        st.error(upload.get("error", "Choose a readable UTF-8 CSV file."))
        return None
    data = upload["text"].encode("utf-8")
    if len(data) > MAX_BYTES:
        st.error("Choose a CSV file of at most 2 MB.")
        return None
    return data
