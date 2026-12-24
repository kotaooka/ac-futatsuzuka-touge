local here = ac.getFolder(ac.FolderID.ACApps) .. '/lua/futatsuzuka_ai/'
local raw = io.load(here .. 'jobs.json')
local jobs = raw and JSON.parse(raw) or nil
local rows = {}
local t, last, saved, done = 0, 0, 0, false
local auto = false
local shake = {}
local frames, slow, since = 0, 0, 0

function windowMain()
  ui.text(string.format('t %.0f', t))
end

function script.update(dt)
  if not jobs or done then return end
  t = t + dt
  frames, slow, since = frames + 1, math.max(slow, dt), since + dt
  if t > 2 and t < 12 then ac.tryToStart(true) end
  if t > 6 and not auto then
    auto = true
    pcall(function() physics.setCarAutopilot(true) end)
  end
  for i = 0, ac.getSim().carsCount - 1 do
    shake[i] = math.max(shake[i] or 0, math.abs(ac.getCar(i).acceleration.y))
  end
  if t - last >= 0.2 then
    last = t
    local sim = ac.getSim()
    for i = 0, sim.carsCount - 1 do
      local c = ac.getCar(i)
      rows[#rows + 1] = string.format('%.1f,%d,%.5f,%.1f,%d,%.2f,%.2f,%.2f,%.3f,%.3f,%.3f,%.3f,%d,%d,%d,%d,%.2f,%.1f,%.1f', t, i, c.splinePosition, c.speedKmh, c.collidedWith,
        c.position.x, c.position.y, c.position.z, c.damage[0], c.damage[1], c.damage[2], c.damage[3], c.wheelsOutside, c.lapCount, c.lapTimeMs, c.previousLapTimeMs, shake[i] or 0, since / math.max(frames, 1) * 1000, slow * 1000)
      shake[i] = 0
    end
    frames, slow, since = 0, 0, 0
  end
  if t - saved >= 5 then
    saved = t
    io.save(here .. 'log.csv', table.concat(rows, '\n'))
  end
  if t > jobs.seconds then
    done = true
    io.save(here .. 'log.csv', table.concat(rows, '\n'))
    io.save(here .. 'result.txt', 'done')
    ac.shutdownAssettoCorsa()
  end
end
