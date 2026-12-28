import { memo, useLayoutEffect, useRef } from 'react'

const columns = 36
const rows = 24
const nodes = [
  [7, 10],
  [24, 9],
  [18, 22],
  [32, 16],
  [12, 16],
]

// Fixed isometric projection. Vary the height of the surface, keeping every
// line and marker attached to the same grid intersections.
const grid = Array.from({ length: rows + 1 }, (_, j) =>
  Array.from({ length: columns + 1 }, (_, i) => {
    const u = i / columns
    const v = j / rows
    const marker = nodes.findIndex(([col, row]) => col === i && row === j)
    return { u, v, marker, x: 28 + 344 * u + 188 * v, base: 210 - 88 * u + 116 * v }
  }),
)

function hill(x: number, y: number) {
  return Math.exp(-x * x - y * y)
}

function place(circle: SVGCircleElement, x: number, y: number) {
  circle.setAttribute('cx', x.toFixed(1))
  circle.setAttribute('cy', y.toFixed(1))
}

function animate(svg: SVGSVGElement) {
  const strips = svg.querySelectorAll('path')
  const markers = svg.querySelectorAll<SVGCircleElement>('.node')
  const probe = svg.querySelector<SVGCircleElement>('.probe')!
  const ripple = svg.querySelector<SVGCircleElement>('.ripple')!
  const reduce = matchMedia('(prefers-reduced-motion: reduce)')
  let visible = false
  let frame = 0
  let previous = 0
  let time = 0
  const pointer = { x: 0, y: 0, targetX: 0, targetY: 0, inside: false, strength: 0 }
  const wave = { x: 0, y: 0, age: 1 }

  function draw() {
    const drift = Math.sin(time * 0.68)
    const swell = Math.sin(time * 1.08)
    const left = Math.sin(time * 0.87)
    const peakX = 0.67 + 0.038 * drift
    const peakY = 0.39 + 0.031 * swell
    const mainHeight = 158 + 12 * swell
    const sideHeight = 91 - 16 * drift
    const frontHeight = 52 + 13 * left
    const touch = pointer.strength > 0.001
    let nearest = Infinity
    let last: string[] = []

    for (const [j, row] of grid.entries()) {
      const line = row.map(({ u, v, x, base, marker }) => {
        let y =
          base -
          mainHeight * hill((u - peakX) / 0.216, (v - peakY) / 0.34) -
          sideHeight * hill((u - 0.18 + 0.033 * left) / 0.203, (v - 0.47) / 0.37) -
          frontHeight * hill((u - 0.48 - 0.05 * swell) / 0.214, (v - 1.02) / 0.29)

        let pull = 0
        if (touch) {
          const dx = pointer.x - x
          const dy = pointer.y - y
          pull = pointer.strength * hill(dx / 88, dy / 72)
          nearest = Math.min(nearest, dx * dx + dy * dy)
          x += dx * pull * 0.19
          y -= 30 * Math.tanh(y / 80) * pull
        }
        if (wave.age < 1) {
          const distance = Math.sqrt((x - wave.x) ** 2 + (y - wave.y) ** 2)
          const phase = (distance - 325 * wave.age) / 38
          y += 22 * Math.cos(phase * 2.5) * Math.exp(-phase * phase) * (1 - wave.age) ** 2
        }
        if (marker >= 0) {
          place(markers[marker], x, y)
          markers[marker].setAttribute('r', (5.3 + 2.6 * pull ** 2).toFixed(2))
        }
        return x.toFixed(1) + ',' + y.toFixed(1)
      })

      // Draw from back to front. Each strip hides the lines behind the peaks.
      let d = 'M' + line.join(' ')
      if (j > 0) {
        d += 'L' + [...last].reverse().join(' ') + 'Z'
        for (let i = 1; i < columns; i++) d += 'M' + last[i] + 'L' + line[i]
      }
      strips[j].setAttribute('d', d)
      last = line
    }

    place(probe, pointer.x, pointer.y)
    probe.setAttribute('opacity', String(pointer.strength * Math.exp(-nearest / 1400)))
    ripple.setAttribute('r', String(6 + 88 * wave.age))
    ripple.setAttribute('opacity', String(0.75 * Math.max(0, 1 - 2 * wave.age) ** 2))
  }

  function tick(now: number) {
    frame = requestAnimationFrame(tick)
    // Save work at rest, with a quicker response during direct interaction.
    const active = pointer.inside || pointer.strength > 0.001 || wave.age < 1
    if (now - previous < (active ? 15 : 32)) return
    const dt = Math.min((now - previous) / 1000, 0.05)
    previous = now
    time += dt
    wave.age = Math.min(1, wave.age + dt)
    const follow = 1 - Math.exp(-dt * 18)
    pointer.x += (pointer.targetX - pointer.x) * follow
    pointer.y += (pointer.targetY - pointer.y) * follow
    pointer.strength += (Number(pointer.inside) - pointer.strength) * (1 - Math.exp(-dt * 10))
    draw()
  }

  function move(event: PointerEvent) {
    if (reduce.matches || !event.isPrimary) return
    const box = svg.getBoundingClientRect()
    pointer.targetX = ((event.clientX - box.left) / box.width) * svg.viewBox.baseVal.width
    pointer.targetY = ((event.clientY - box.top) / box.height) * svg.viewBox.baseVal.height
    if (!pointer.inside) {
      pointer.x = pointer.targetX
      pointer.y = pointer.targetY
    }
    pointer.inside = true
  }

  function press(event: PointerEvent) {
    if (event.button !== 0 || !event.isPrimary || reduce.matches) return
    move(event)
    wave.x = pointer.targetX
    wave.y = pointer.targetY
    wave.age = 0
    place(ripple, wave.x, wave.y)
  }

  function leave() {
    pointer.inside = false
  }

  function updatePlayback() {
    cancelAnimationFrame(frame)
    if (!visible || document.hidden || reduce.matches) {
      leave()
      pointer.strength = 0
      wave.age = 1
      if (reduce.matches) time = 0
      draw()
      return
    }
    previous = performance.now()
    frame = requestAnimationFrame(tick)
  }

  draw()
  const observer = new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting
    updatePlayback()
  })
  observer.observe(svg)
  reduce.addEventListener('change', updatePlayback)
  document.addEventListener('visibilitychange', updatePlayback)
  svg.addEventListener('pointerenter', move)
  svg.addEventListener('pointermove', move)
  svg.addEventListener('pointerdown', press)
  svg.addEventListener('pointerleave', leave)
  svg.addEventListener('pointercancel', leave)
  return () => {
    cancelAnimationFrame(frame)
    observer.disconnect()
    reduce.removeEventListener('change', updatePlayback)
    document.removeEventListener('visibilitychange', updatePlayback)
    svg.removeEventListener('pointerenter', move)
    svg.removeEventListener('pointermove', move)
    svg.removeEventListener('pointerdown', press)
    svg.removeEventListener('pointerleave', leave)
    svg.removeEventListener('pointercancel', leave)
  }
}

export default memo(function Surface() {
  const ref = useRef<SVGSVGElement>(null)
  useLayoutEffect(() => animate(ref.current!), [])
  return (
    <svg ref={ref} className="surface" viewBox="0 0 590 364" aria-hidden="true" fill="none">
      <g stroke="currentColor" strokeWidth="0.9" strokeLinejoin="round" fill="var(--paper)">
        {grid.map((_, j) => (
          <path key={j} fill={j === 0 ? 'none' : undefined} />
        ))}
      </g>
      <g fill="var(--accent)" stroke="var(--paper)" strokeWidth="2">
        {nodes.map(([i]) => (
          <circle key={i} className="node" r="5.3" />
        ))}
      </g>
      <circle
        className="probe"
        opacity="0"
        r="10"
        stroke="var(--accent)"
        fill="var(--accent)"
        fillOpacity=".12"
      />
      <circle className="ripple" opacity="0" stroke="var(--accent)" strokeWidth="1.6" />
    </svg>
  )
})
