-- SPDX-License-Identifier: MIT
-- Copyright (c) 2026 Marsmensch <marsmensch+928334@users.noreply.github.com>
--
-- Independent Dot-Accurate Mesen 2 Headless Verification Script (--testrunner)
-- Usage:
--   /Applications/Mesen.app/Contents/MacOS/Mesen --testRunner nes/verify_mesen.lua nes/super_giovanni_1985_nrom40k.nes
--   /Applications/Mesen.app/Contents/MacOS/Mesen --testRunner nes/verify_mesen.lua nes/super_giovanni_1986_unrom128k.nes

local RAM = emu.memType.nesInternalRam
local target_stages = 10
local max_frames = 5400

local function out(msg)
  print(msg)
  emu.log(msg)
end

-- The Python reference uses seed $1985 and difficulty 3. Each row has 16 tiles.
local empty = string.rep("0", 16)
local ground = string.rep("1", 32)
local expected = {
  [0x8000] = empty:rep(8) .. "0000000000000332" .. empty:rep(3) .. ground,
  [0xC000] = empty:rep(5) .. "0002200000000000" .. empty:rep(2)
      .. "3023300000303333" .. "0000000009300300" .. empty:rep(2) .. ground,
}

local booted = false
local frame = 0
local pressed_sel = false
local pressed_start = false
local prev_done = 0
local prev_telem_start = 0
local forge_start_cyc = 0
local forge_cycles = {}
local stage_hashes = {}
local stage_unique = {}
local unique_count = 0
local boss_stages = 0
local min_sp = 0xFF
local sprite_ovf = 0
local finished = false

local function fnv1a_224(base_addr)
  -- 32-bit FNV-1a over 224 bytes (Lua 5.4 exact integer ops)
  local h = 0x811C9DC5
  for i = 0, 223 do
    local b = emu.read(base_addr + i, RAM)
    h = (h ~ b) & 0xFFFFFFFF
    h = (h * 0x01000193) & 0xFFFFFFFF
  end
  return h
end

emu.addEventCallback(function()
  if finished then return end
  local in_title = emu.read(0x079E, RAM)
  local next_ready = emu.read(0x00F7, RAM)
  local pl_frame = emu.read(0x0097, RAM)
  if in_title == 1 and next_ready == 1 then
    if not pressed_sel then
      emu.setInput({ select = true, start = false }, 0)
      pressed_sel = true
    elseif not pressed_start and pl_frame >= 80 then
      emu.setInput({ select = false, start = true }, 0)
      pressed_start = true
    else
      emu.setInput({ select = false, start = false }, 0)
    end
  else
    emu.setInput({ select = false, start = false }, 0)
  end
end, emu.eventType.inputPolled)

emu.addEventCallback(function()
  if finished then return end
  frame = frame + 1
  local nmi_active = emu.read(0x00F6, RAM)
  if not booted then
    if nmi_active == 1 and frame >= 5 then
      booted = true
      prev_done = emu.read(0x00FE, RAM)
      prev_telem_start = emu.read(0x00FD, RAM)
    end
    return
  end

  local st = emu.getState()
  local sp = st["cpu.sp"] or 0xFF
  if sp < min_sp then
    min_sp = sp
  end
  if st["ppu.statusFlags.spriteOverflow"] then
    sprite_ovf = sprite_ovf + 1
  end

  local cyc = st["cpu.cycleCount"] or 0
  local telem_start = emu.read(0x00FD, RAM)
  if prev_telem_start == 0 and telem_start == 1 then
    forge_start_cyc = cyc
  elseif prev_telem_start == 1 and telem_start == 0 and forge_start_cyc > 0 then
    table.insert(forge_cycles, cyc - forge_start_cyc)
    forge_start_cyc = 0
  end
  prev_telem_start = telem_start

  local done_cnt = emu.read(0x00FE, RAM)
  if done_cnt ~= prev_done then
    prev_done = done_cnt
    local stg = emu.read(0x0789, RAM)
    if stg ~= #stage_hashes + 1 then
      finished = true
      out("MESEN_SUMMARY status=FAIL unexpected stage " .. stg)
      emu.stop(1)
      return
    end
    local boss_type = emu.read(0x07A5, RAM)
    local fx_type = emu.read(0x07A1, RAM)
    local lives = emu.read(0x009C, RAM)
    local h = fnv1a_224(0x0100)
    table.insert(stage_hashes, string.format("%08X", h))
    if not stage_unique[h] then
      stage_unique[h] = true
      unique_count = unique_count + 1
    end
    if boss_type ~= 0 then
      boss_stages = boss_stages + 1
    end
    out(string.format("MESEN_STAGE stg=%d hash=%08X boss=%d fx=%d lives=%d frame=%d", stg, h, boss_type, fx_type, lives, frame))
    if #stage_hashes == 1 then
      local hex = {}
      for i = 0, 223 do hex[i + 1] = string.format("%X", emu.read(0x0100 + i, RAM)) end
      local tiles = table.concat(hex)
      local reset = emu.read(0xFFFC, emu.memType.nesMemory) + 256 * emu.read(0xFFFD, emu.memType.nesMemory)
      if tiles ~= expected[reset] then
        finished = true
        out("MESEN_SUMMARY status=FAIL Stage 1 tile mismatch: " .. tiles)
        emu.stop(1)
        return
      end
      out("MESEN_STG1_TILES " .. tiles)
      out("MESEN_STAGE1_PARITY 224/224")
    end
    if #stage_hashes >= target_stages then
      local sum_c = 0
      for _, v in ipairs(forge_cycles) do sum_c = sum_c + v end
      local avg_c = (#forge_cycles > 0) and math.floor(sum_c / #forge_cycles) or 0
      local avg_s = avg_c / 1789773.0
      local ok = (unique_count == target_stages and #forge_cycles > 0 and min_sp >= 0xE0 and sprite_ovf == 0)
      out(string.format(
        "MESEN_SUMMARY status=%s reached=%d/%d unique=%d/%d boss=%d frame_avg_bg_cyc=%d avg_bg_sec=%.3f frame_min_sp=$%02X spr_ovf=%d frames=%d",
        ok and "PASS" or "FAIL", #stage_hashes, target_stages, unique_count, target_stages, boss_stages, avg_c, avg_s, min_sp, sprite_ovf, frame
      ))
      finished = true
      emu.stop(ok and 0 or 1)
    end
  end

  if frame >= max_frames then
    out(string.format(
      "MESEN_SUMMARY status=TIMEOUT reached=%d/%d unique=%d frame_min_sp=$%02X spr_ovf=%d",
      #stage_hashes, target_stages, unique_count, min_sp, sprite_ovf
    ))
    finished = true
    emu.stop(2)
  end
end, emu.eventType.endFrame)
