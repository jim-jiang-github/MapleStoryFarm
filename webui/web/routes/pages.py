# -*- coding: utf-8 -*-
"""静态页面：主页、手机监控页、引导箭头、页面版本号。"""
from fastapi.responses import JSONResponse, HTMLResponse, Response
from fastapi import APIRouter

from infra import paths as apppaths

router = APIRouter()


INDEX = apppaths.res_file("index.html")
NAV_ARROW = apppaths.res_file("nav-arrow.svg")
NAV_ARROW_PNG = apppaths.res_file("nav-arrow.png")
PROFILE_CSS = apppaths.res_file("static/profiles.css")
PROFILE_JS = apppaths.res_file("static/profiles.js")


@router.get("/", response_class=HTMLResponse)
async def index():
    return HTMLResponse(
        INDEX.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@router.get("/static/profiles.css")
async def profile_css():
    return Response(
        PROFILE_CSS.read_bytes(), media_type="text/css",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@router.get("/static/profiles.js")
async def profile_js():
    return Response(
        PROFILE_JS.read_bytes(), media_type="application/javascript",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@router.get("/nav-arrow.svg")
async def nav_arrow():
    return Response(NAV_ARROW.read_bytes(), media_type="image/svg+xml",
                    headers={"Cache-Control": "no-store, max-age=0"})


@router.get("/nav-arrow.png")
async def nav_arrow_png():
    return Response(NAV_ARROW_PNG.read_bytes(), media_type="image/png",
                    headers={"Cache-Control": "no-store, max-age=0"})


# 手机监控页：只取 640px 缩略图 + 几十字节状态，2 秒一次约 50 kbps。
# 免费隧道只剩 200 kbps 时主页面（H.264）会很勉强，这一页却完全够用。
MOBILE = apppaths.res_file("m.html")


@router.get("/m", response_class=HTMLResponse)
async def mobile():
    try:
        html = MOBILE.read_text(encoding="utf-8")
    except OSError:
        return HTMLResponse("<h1>m.html 不见了</h1>", status_code=500)
    return HTMLResponse(html, headers={"Cache-Control": "no-store, max-age=0"})


@router.get("/api/ver")
async def html_ver():
    """主页和引导图片的版本号；任一文件变化都让前端自动刷新。"""
    try:
        parts = []
        for path in (INDEX, NAV_ARROW_PNG, NAV_ARROW, PROFILE_CSS, PROFILE_JS):
            st = path.stat()
            parts.append(f"{st.st_mtime_ns}-{st.st_size}")
        return JSONResponse({"ver": "|".join(parts)})
    except OSError as e:
        return JSONResponse({"ver": "", "error": str(e)})
