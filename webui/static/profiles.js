function createProfileApi(fetchRequest) {
  async function post(url, body) {
    const response = await fetchRequest(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      cache: "no-store"
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok || data.ok === false || (data.error && data.ok !== true)) {
      throw new Error(data.msg || data.error || ("HTTP " + response.status));
    }
    return data;
  }

  return {
    async list() {
      const response = await fetchRequest("/api/profiles", { cache: "no-store" });
      if (!response.ok) throw new Error("读取角色失败");
      return response.json();
    },
    create: (name) => post("/api/profiles", { name }),
    select: (id) => post("/api/profiles/select", { id }),
    delete: (id) => post("/api/profiles/delete", { id }),
    async threshold(id) {
      const response = await fetchRequest("/api/profiles/" + encodeURIComponent(id) + "/char-threshold", { cache: "no-store" });
      const data = await response.json();
      if (!response.ok || data.ok === false) throw new Error(data.msg || ("HTTP " + response.status));
      return data.thresh;
    },
    setThreshold: (id, value) => post("/api/profiles/" + encodeURIComponent(id) + "/char-threshold", { thresh: value }),
  };
}

function createProfilePanel({ api, toast, refreshCharAfterProfile, openProfileTemplate }) {
  const $ = (id) => document.getElementById(id);
  let profileData = null;
  const profileBusy = $("profileBusy"), profileBusyText = $("profileBusyText");
  let profileBusyOn = false;
  function setProfileBusy(on, text) {
    profileBusyOn = !!on;
    if (profileBusyOn) {
      profileBusyText.textContent = text || "正在处理角色…";
      profileBusy.classList.add("show");
      document.body.classList.add("profile-busy");
    } else {
      profileBusy.classList.remove("show");
      document.body.classList.remove("profile-busy");
    }
  }
  function blockProfileInput(e) {
    if (!profileBusyOn) return;
    e.preventDefault();
    e.stopPropagation();
  }
  window.addEventListener("keydown", blockProfileInput, true);
  window.addEventListener("keyup", blockProfileInput, true);
  window.addEventListener("pointerdown", blockProfileInput, true);
  window.addEventListener("wheel", blockProfileInput, { capture: true, passive: false });

  const select = $("profileSelect"), menu = $("profileMenu");
  let menuAttached = false;
  const pendingThresholds = new Map();
  async function loadThreshold(id, input, value) {
    try {
      if (pendingThresholds.has(id)) await pendingThresholds.get(id);
      const threshold = await api.threshold(id);
      if (typeof threshold !== "number" || !Number.isFinite(threshold)) throw new Error("识别准确度无效");
      input.value = threshold.toFixed(2);
      value.textContent = input.value;
      input.disabled = false;
    } catch (err) {
      value.textContent = "加载失败";
      toast("读取识别准确度失败：" + err.message, true);
    }
  }
  function saveThreshold(id, input, value) {
    input.disabled = true;
    const operation = (async () => {
      try {
        const result = await api.setThreshold(id, Number(input.value));
        input.value = result.thresh.toFixed(2);
        value.textContent = input.value;
      } catch (err) {
        toast("保存识别准确度失败：" + err.message, true);
        try {
          const threshold = await api.threshold(id);
          input.value = threshold.toFixed(2);
          value.textContent = input.value;
        } catch (readErr) {
          value.textContent = "加载失败";
          toast("读取识别准确度失败：" + readErr.message, true);
          return;
        }
      }
      input.disabled = false;
    })();
    pendingThresholds.set(id, operation);
    operation.finally(() => {
      if (pendingThresholds.get(id) === operation) pendingThresholds.delete(id);
    });
  }
  function closeMenu() {
    if (menuAttached) return;
    menu.hidden = true;
    select.setAttribute("aria-expanded", "false");
  }
  function setMenuAttached(attached) {
    menuAttached = !!attached;
    if (menuAttached) {
      menu.hidden = false;
      select.setAttribute("aria-expanded", "true");
    } else {
      closeMenu();
    }
  }
  select.addEventListener("click", () => {
    menu.hidden = !menu.hidden;
    select.setAttribute("aria-expanded", String(!menu.hidden));
  });
  document.addEventListener("pointerdown", (e) => {
    if (menuAttached) return;
    if (!select.contains(e.target) && !menu.contains(e.target)) closeMenu();
  });
  document.addEventListener("keydown", (e) => {
    if (menuAttached) return;
    if (e.key === "Escape" && !menu.hidden) {
      closeMenu();
      select.focus();
    }
  });

  function paintProfiles(data) {
    profileData = data;
    const active = data.profiles.find(p => p.id === data.active);
    const selected = data.profiles.find(p => p.id === data.selected);
    $("profileSelectedName").textContent = selected ? selected.name : data.selected;
    const avatar = $("profileAvatar");
    const fallback = document.createElement("span");
    fallback.textContent = (selected ? selected.name : "角").slice(0, 1);
    const avatarImage = document.createElement("img");
    avatarImage.alt = "";
    avatarImage.hidden = true;
    avatarImage.addEventListener("load", () => {
      avatarImage.hidden = false;
      fallback.hidden = true;
    });
    avatarImage.addEventListener("error", () => {
      avatarImage.hidden = true;
      fallback.hidden = false;
    });
    avatar.replaceChildren(fallback, avatarImage);
    if (selected) {
      avatarImage.src = "/api/profiles/" + encodeURIComponent(selected.id) + "/template.png?v=" + Date.now();
    }
    $("profileList").replaceChildren(...data.profiles.map(p => {
      const row = document.createElement("div");
      row.className = "profile-item" + (p.id === data.selected ? " active" : "");
      const details = document.createElement("div");
      details.className = "profile-item-details";
      const name = document.createElement("button");
      name.type = "button";
      name.className = "profile-item-name";
      name.textContent = p.name;
      name.addEventListener("click", () => switchProfile(p.id));
      details.appendChild(name);
      const template = document.createElement("button");
      template.type = "button";
      template.className = "profile-template";
      template.setAttribute("aria-label", "管理角色「" + p.name + "」的名字牌图片");
      template.addEventListener("click", () => {
        closeMenu();
        openProfileTemplate(p.id, p.name);
      });
      const image = document.createElement("img");
      image.alt = p.name + "的名字牌";
      image.hidden = true;
      const label = document.createElement("span");
      label.textContent = "⚠ 上传名字截图";
      image.addEventListener("load", () => {
        image.hidden = false;
        label.hidden = true;
      });
      image.addEventListener("error", () => {
        image.hidden = true;
        label.hidden = false;
      });
      template.appendChild(image);
      template.appendChild(label);
      image.src = "/api/profiles/" + encodeURIComponent(p.id) + "/template.png?v=" + Date.now();
      details.appendChild(template);
      const accuracy = document.createElement("div");
      accuracy.className = "profile-accuracy";
      const accuracyLabel = document.createElement("span");
      accuracyLabel.textContent = "识别准确度";
      const input = document.createElement("input");
      input.type = "range";
      input.className = "rng";
      input.min = "0.30";
      input.max = "0.95";
      input.step = "0.01";
      input.disabled = true;
      input.setAttribute("aria-label", "角色「" + p.name + "」的识别准确度");
      const value = document.createElement("b");
      value.textContent = "加载中";
      input.addEventListener("input", () => { value.textContent = Number(input.value).toFixed(2); });
      input.addEventListener("change", () => saveThreshold(p.id, input, value));
      accuracy.appendChild(accuracyLabel);
      accuracy.appendChild(input);
      accuracy.appendChild(value);
      details.appendChild(accuracy);
      loadThreshold(p.id, input, value);
      row.appendChild(details);
      const action = document.createElement("span");
      action.className = "profile-item-action";
      if (p.id !== data.selected) {
        const del = document.createElement("button");
        del.type = "button";
        del.className = "profile-item-delete";
        del.textContent = "×";
        del.setAttribute("aria-label", "删除角色「" + p.name + "」");
        del.addEventListener("click", () => askDeleteProfile(p.id));
        action.appendChild(del);
      }
      row.appendChild(action);
      return row;
    }));
    $("profileStatus").textContent = data.active === data.selected
      ? `当前角色：${active.name}`
      : `当前仍是 ${active.name}；正在切换为 ${selected.name}。`;
  }
  async function refreshProfiles() {
    paintProfiles(await api.list());
  }
  async function switchProfile(target) {
    closeMenu();
    if (profileData && target === profileData.selected) return;
    setProfileBusy(true, "正在切换角色…");
    try {
      const result = await api.select(target);
      paintProfiles(result);
      await refreshCharAfterProfile();
      toast(result.stopped && result.stopped.length
        ? "已自动停止" + result.stopped.join("、") + "并切换角色"
        : "角色已切换");
    } catch (err) {
      toast(err.message, true);
    } finally {
      setProfileBusy(false);
    }
  }
  $("profileAdd").addEventListener("click", async () => {
    closeMenu();
    const name = prompt("请输入新角色名称");
    if (name === null) return;
    setProfileBusy(true, "正在创建并切换角色…");
    try {
      const result = await api.create(name);
      paintProfiles(result);
      await refreshCharAfterProfile();
      toast("角色已创建并切换");
    } catch (err) {
      try {
        await refreshProfiles();
      } catch (refreshErr) {
        toast(`${err.message}；刷新角色列表失败：${refreshErr.message}`, true);
        return;
      }
      toast(err.message, true);
    } finally {
      setProfileBusy(false);
    }
  });
  let pendingProfileDelete = null;
  function closeProfileConfirm() {
    pendingProfileDelete = null;
    $("profileConfirmBox").classList.remove("open");
  }
  function askDeleteProfile(id) {
    if (!id || id === profileData.selected) {
      toast("当前选中的角色不能删除", true);
      return;
    }
    const selected = profileData.profiles.find(p => p.id === id);
    if (!selected) return;
    closeMenu();
    $("profileDeleteDesc").textContent =
      "将停止自动任务，并删除角色「" + selected.name + "」及其全部独立配置。";
    pendingProfileDelete = id;
    $("profileConfirmBox").classList.add("open");
  }
  $("profileDelCancel").addEventListener("click", closeProfileConfirm);
  $("profileConfirmBox").addEventListener("click", (e) => {
    if (e.target === $("profileConfirmBox")) closeProfileConfirm();
  });
  $("profileDelOk").addEventListener("click", async () => {
    const id = pendingProfileDelete;
    closeProfileConfirm();
    if (!id) return;
    setProfileBusy(true, "正在删除角色…");
    try {
      const result = await api.delete(id);
      paintProfiles(result);
      await refreshCharAfterProfile();
      toast(result.stopped && result.stopped.length
        ? "已自动停止" + result.stopped.join("、") + "并删除角色"
        : "角色已删除");
    } catch (err) {
      toast(err.message, true);
    } finally {
      setProfileBusy(false);
    }
  });
  refreshProfiles().catch(err => toast(err.message, true));


  return {
    closeConfirm: closeProfileConfirm,
    refresh: refreshProfiles,
    setMenuAttached,
  };
}
