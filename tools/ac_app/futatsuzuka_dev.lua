local here = ac.getFolder(ac.FolderID.ACApps) .. '/lua/futatsuzuka_dev/'
local jobs = nil
local raw = io.load(here .. 'jobs.json')
if raw then jobs = JSON.parse(raw) end
local out = {}
local t, index, wait, busy, cam = 0, 1, 0, false, nil
local finished = false
local frames, span = 0, 0

local function note(text)
  out[#out + 1] = text
  io.save(here .. 'result.txt', table.concat(out, '\n'))
end

function windowMain()
  ui.text('job ' .. index)
end

local function telemetry()
  local c = ac.getCar(0)
  local w = c.wheels
  note(string.format('car t=%.1f pos=%.2f,%.2f,%.2f speed=%.1f load=%.0f,%.0f,%.0f,%.0f fps=%.0f',
    t, c.position.x, c.position.y, c.position.z, c.speedKmh, w[0].load, w[1].load, w[2].load, w[3].load, ac.getSim().fps))
end

function script.update(dt)
  if not jobs or finished then return end
  t = t + dt
  if t < (jobs.delay or 8) then
    if t > 2 then ac.tryToStart(true) end
    return
  end
  if wait == 0 and index == 1 and not cam then
    telemetry()
    ac.setAppsHidden(true)
    cam = ac.grabCamera('futatsuzuka screenshots')
    if not cam then note('camera is busy') finished = true return end
    cam.ownShare = 1
  end
  if jobs.rays then
    local found = {}
    for i, ray in ipairs(jobs.rays) do
      found[i] = string.format('%.3f', physics.raycastTrack(vec3(ray[1], ray[2], ray[3]), vec3(ray[4], ray[5], ray[6]), ray[7]))
    end
    io.save(here .. 'rays.txt', table.concat(found, '\n'))
    jobs.rays = nil
  end
  local job = jobs.shots[index]
  if not job then
    telemetry()
    note('done')
    finished = true
    cam:dispose()
    if jobs.quit then ac.shutdownAssettoCorsa() end
    return
  end
  if not busy then
    cam.transform.position = vec3(job.pos[1], job.pos[2], job.pos[3])
    cam.transform.look = vec3(job.look[1], job.look[2], job.look[3]):normalize()
    cam.transform.up = vec3(0, 1, 0)
    cam.fov = job.fov or 60
    cam:normalize()
    wait = wait + dt
    if wait > (jobs.settle or 1.5) / 2 then frames, span = frames + 1, span + dt end
    if wait > (jobs.settle or 1.5) then
      busy = true
      local rate = span > 0 and frames / span or 0
      frames, span = 0, 0
      ac.makeScreenshot(here .. job.name .. '.jpg', ac.ScreenshotFormat.JPG, function(err)
        note(job.name .. ' ' .. tostring(err) .. string.format(' fps=%.0f', rate))
        index, wait, busy = index + 1, 0.001, false
      end)
    end
  end
end
