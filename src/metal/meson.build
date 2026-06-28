metal = get_option('metal')
metal_frameworks = disabler()

metal = metal.require(host_machine.system() == 'darwin',
  error_message: 'Metal is only supported on macOS.')

if metal.allowed()
  objc = add_languages('objc', required: metal, native: false)
  metal = metal.require(objc,
    error_message: 'An Objective-C compiler is required for Metal support.')

  metal_frameworks = dependency('appleframeworks',
    modules: ['Foundation', 'Metal', 'QuartzCore', 'CoreGraphics'],
    required: metal,
  )
  metal = metal.require(metal_frameworks.found())
endif

components.set('metal', metal.allowed())

metal_spirv_cross = dependency('spirv-cross-c', required: metal)
metal = metal.require(metal_spirv_cross.found())

# spirv-cross-c.pc only declares -lspirv-cross-c but its static archive requires
# the full C++ set of spirv-cross sub-libraries as transitive dependencies.
# Probe for them individually so that the linker sees the complete closure.
_spvc_extra = []
foreach _lib : ['spirv-cross-msl', 'spirv-cross-hlsl', 'spirv-cross-glsl',
                 'spirv-cross-core', 'spirv-cross-cpp',
                 'spirv-cross-reflect', 'spirv-cross-util']
  _found = cc.find_library(_lib, required: false)
  if _found.found()
    _spvc_extra += [_found]
  endif
endforeach

if metal.allowed()
  # ARC is needed for correct ObjC memory management in the Metal backend.
  add_project_arguments(['-fobjc-arc'], language: 'objc')


  build_deps += declare_dependency(
    dependencies: [metal_frameworks, metal_spirv_cross] + _spvc_extra
  )

  sources += [
    'metal/context.m',
    'metal/formats.m',
    'metal/gpu.m',
    'metal/gpu_buf.m',
    'metal/gpu_pass.m',
    'metal/gpu_tex.m',
    'metal/swapchain.m',
  ]

  tests += 'metal.m'
else
  sources += 'metal/stubs.c'
endif
