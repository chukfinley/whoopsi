##### hrv_stress @080cd402 sz0x3f0 #####

/* WARNING: Globals starting with '_' overlap smaller symbols at the same address */

void FUN_080cd402(undefined4 param_1,uint param_2)

{
  char cVar1;
  byte bVar2;
  char *pcVar3;
  int iVar4;
  undefined4 uVar5;
  float fVar6;
  int iVar7;
  int iVar8;
  float *pfVar9;
  int iVar10;
  uint uVar11;
  int iVar12;
  uint uVar13;
  int iVar14;
  code *UNRECOVERED_JUMPTABLE;
  uint in_fpscr;
  float fVar15;
  float fVar16;
  float fVar17;
  undefined4 extraout_s1;
  undefined4 extraout_s1_00;
  float fVar18;
  float fVar19;
  float fVar20;
  float fVar21;
  float fVar22;
  undefined8 uVar23;
  uint in_stack_00000008;
  byte bStack0000000c;
  byte bStack0000000d;
  ushort uStack000000dc;
  ushort uStack000000de;
  undefined8 uStack_70;
  uint uStack_68;
  undefined4 uStack_64;
  undefined8 uStack_60;
  undefined1 auStack_58 [36];
  
  pcVar3 = _DAT_080cd7fc;
  fVar17 = fRam080cd7f8;
  iVar12 = 0;
  *(float *)(_DAT_080cd7fc + 0x10) = fRam080cd7f8;
  cVar1 = pcVar3[3];
  pcVar3[3] = cVar1 + 1U;
  pcVar3[5] = '\0';
  uVar11 = (uint)bStack0000000d;
  uVar13 = _bStack0000000c & 0xff;
  if (uVar11 <= bStack0000000c >> 1) {
    if (1 < (byte)(cVar1 + 1U)) {
      pcVar3[4] = '\x01';
      FUN_0800831c((int)&uStack_70 + 4,0x20);
      thunk_EXT_FUN_000bba84((int)&uStack_70 + 4,0x20);
      uStack_70._0_4_ = (uint)(byte)pcVar3[4];
      thunk_EXT_FUN_000bbc18(3,0x80cd800,(int)&uStack_70 + 4,pcVar3[3]);
    }
    pcVar3[5] = '\x01';
  }
  FUN_0800831c(&uStack_60,0x20);
  thunk_EXT_FUN_000bba84(&uStack_60,0x20);
  uStack_64 = FUN_080f89ac();
  uStack_68 = (uint)uStack000000de;
  uStack_70._4_4_ = (uint)uStack000000dc;
  uStack_70._0_4_ = uVar13;
  thunk_EXT_FUN_000bbc18(3,s__shrv_stress_pos__d_all__d_act_l_080cd828,&uStack_60,uVar11);
  if ((param_2 < uVar11) ||
     ((uStack_70 = CONCAT44(uStack_70._4_4_,(uint)uStack_70),
      uStack_60 = CONCAT44(uStack_60._4_4_,(undefined4)uStack_60), (uVar13 - uVar11) + 1 < 3 &&
      (uStack_70 = CONCAT44(uStack_70._4_4_,(uint)uStack_70),
      uStack_60 = CONCAT44(uStack_60._4_4_,(undefined4)uStack_60), 0x14 < uVar11)))) {
    pcVar3[2] = '\0';
    iVar7 = 0;
    fVar6 = fVar17;
    if (0x32 < uVar13) {
      iVar7 = uVar13 - 0x32;
    }
    while (iVar4 = iVar7, iVar4 < (int)(uint)bStack0000000c) {
      iVar8 = 0;
      for (; iVar4 < (int)(uint)bStack0000000c; iVar4 = iVar4 + 1) {
        fVar20 = *(float *)(&stack0x00000010 + iVar4 * 4);
        uVar11 = in_fpscr & 0xfffffff | (uint)(fVar20 < 0.0) << 0x1f | (uint)(fVar20 == 0.0) << 0x1e
        ;
        in_fpscr = uVar11 | (uint)NAN(fVar20) << 0x1c;
        bVar2 = (byte)(uVar11 >> 0x18);
        if ((bool)(bVar2 >> 6 & 1) || bVar2 >> 7 != ((byte)(in_fpscr >> 0x1c) & 1)) break;
        iVar8 = iVar8 + 1;
      }
      iVar7 = iVar4 + 1;
      if (4 < iVar8) {
        iVar10 = iVar4 - iVar8;
        fVar20 = fVar17;
        for (iVar14 = iVar10; iVar14 < iVar4 + -1; iVar14 = iVar14 + 1) {
          fVar20 = *(float *)(&stack0x00000010 + iVar14 * 4) + fVar20;
        }
        fVar15 = (float)VectorSignedToFloat(iVar8,(byte)(in_fpscr >> 0x16) & 3);
        fVar20 = fVar20 / fVar15;
        iVar8 = 0;
        fVar21 = fVar20 * fRam080cd85c;
        fVar15 = fVar17;
        fVar16 = fVar17;
        for (; iVar10 < iVar4 + -1; iVar10 = iVar10 + 1) {
          iVar14 = iVar10 * 4;
          pfVar9 = (float *)((int)&stack0x0000000c + iVar10 * 4);
          fVar18 = *(float *)(&stack0x00000010 + iVar14);
          fVar19 = fVar18 * 10.0;
          uVar11 = in_fpscr & 0xfffffff;
          in_fpscr = uVar11 | (uint)(fVar20 * 7.0 <= fVar19) << 0x1d;
          if ((byte)(in_fpscr >> 0x1d) == 0) {
LAB_080cd56c:
            *(float *)(&stack0x00000010 + iVar14) = -fVar18;
LAB_080cd5cc:
            if (3 < iVar8) {
              fVar6 = fVar6 + fVar16;
              iVar12 = iVar12 + iVar8;
              *(float *)(pcVar3 + 0x10) = *(float *)(pcVar3 + 0x10) + fVar15;
            }
            iVar8 = 0;
            fVar15 = fVar17;
            fVar16 = fVar17;
          }
          else {
            fVar22 = fVar20 * 13.0;
            uVar13 = uVar11 | (uint)(fVar19 < fVar22) << 0x1f | (uint)(fVar19 == fVar22) << 0x1e;
            in_fpscr = uVar13 | (uint)(NAN(fVar19) || NAN(fVar22)) << 0x1c;
            bVar2 = (byte)(uVar13 >> 0x18);
            if (!(bool)(bVar2 >> 6 & 1) && bVar2 >> 7 == ((byte)(in_fpscr >> 0x1c) & 1))
            goto LAB_080cd56c;
            if (iVar10 != 0) {
              uVar13 = uVar11 | (uint)(fVar18 < 0.0) << 0x1f | (uint)(fVar18 == 0.0) << 0x1e;
              in_fpscr = uVar13 | (uint)NAN(fVar18) << 0x1c;
              bVar2 = (byte)(uVar13 >> 0x18);
              if ((bool)(bVar2 >> 6 & 1) || bVar2 >> 7 != ((byte)(in_fpscr >> 0x1c) & 1)) {
LAB_080cd5de:
                uVar11 = in_fpscr & 0xfffffff;
                uVar13 = uVar11 | (uint)(fVar18 < 0.0) << 0x1f | (uint)(fVar18 == 0.0) << 0x1e;
                in_fpscr = uVar13 | (uint)NAN(fVar18) << 0x1c;
                bVar2 = (byte)(uVar13 >> 0x18);
                if (!(bool)(bVar2 >> 6 & 1) && bVar2 >> 7 == ((byte)(in_fpscr >> 0x1c) & 1)) {
                  fVar19 = *pfVar9;
                  uVar11 = uVar11 | (uint)(fVar19 < 0.0) << 0x1f | (uint)(fVar19 == 0.0) << 0x1e;
                  in_fpscr = uVar11 | (uint)NAN(fVar19) << 0x1c;
                  bVar2 = (byte)(uVar11 >> 0x18);
                  if (!(bool)(bVar2 >> 6 & 1) && bVar2 >> 7 == ((byte)(in_fpscr >> 0x1c) & 1)) {
                    iVar8 = iVar8 + 1;
                    fVar15 = fVar18 + fVar15;
                    fVar16 = fVar16 + (fVar18 - fVar19) * (fVar18 - fVar19);
                  }
                }
                goto LAB_080cd604;
              }
              fVar19 = *pfVar9;
              uVar13 = uVar11 | (uint)(fVar19 < 0.0) << 0x1f | (uint)(fVar19 == 0.0) << 0x1e;
              in_fpscr = uVar13 | (uint)NAN(fVar19) << 0x1c;
              bVar2 = (byte)(uVar13 >> 0x18);
              if ((bool)(bVar2 >> 6 & 1) || bVar2 >> 7 != ((byte)(in_fpscr >> 0x1c) & 1))
              goto LAB_080cd5de;
              fVar22 = ABS(fVar18 - fVar19);
              uVar11 = uVar11 | (uint)(fVar22 < fVar21) << 0x1f | (uint)(fVar22 == fVar21) << 0x1e;
              in_fpscr = uVar11 | (uint)(NAN(fVar22) || NAN(fVar21)) << 0x1c;
              bVar2 = (byte)(uVar11 >> 0x18);
              if ((bool)(bVar2 >> 6 & 1) || bVar2 >> 7 != ((byte)(in_fpscr >> 0x1c) & 1))
              goto LAB_080cd5de;
              *(float *)(&stack0x00000010 + iVar14) = -fVar18;
              *pfVar9 = -fVar19;
              goto LAB_080cd5cc;
            }
          }
LAB_080cd604:
        }
        if (3 < iVar8) {
          iVar12 = iVar12 + iVar8;
          *(float *)(pcVar3 + 0x10) = *(float *)(pcVar3 + 0x10) + fVar15;
          fVar6 = fVar6 + fVar16;
        }
      }
    }
    if (1 < iVar12) {
      fVar17 = (float)VectorSignedToFloat(iVar12,(byte)(in_fpscr >> 0x16) & 3);
      uVar5 = FUN_08009020(fVar6 / fVar17);
      uVar5 = FUN_080aaf60(uVar5);
      fVar6 = (float)FUN_080090a8(uVar5,extraout_s1);
      fVar17 = (float)VectorSignedToFloat(iVar12,(byte)(in_fpscr >> 0x16) & 3);
      *(float *)(pcVar3 + 0x10) = *(float *)(pcVar3 + 0x10) / fVar17;
    }
    if ((int)param_2 < iVar12) {
      uVar11 = in_fpscr & 0xfffffff | (uint)(*(float *)(pcVar3 + 8) == 0.0) << 0x1e;
      if ((byte)(uVar11 >> 0x1e) == 0) {
        *(float *)(pcVar3 + 8) = fVar6;
      }
      if (in_stack_00000008 < bStack0000000d) {
        *(undefined4 *)(pcVar3 + 0xc) = *(undefined4 *)(pcVar3 + 8);
      }
      if (*(int *)(pcVar3 + 8) != -0x40800000) {
        uVar5 = FUN_08009020();
        uVar5 = FUN_080a9750(uVar5);
        uVar23 = FUN_08008cd8(uVar5,extraout_s1_00,(int)uRam080cd860,
                              (int)((ulonglong)uRam080cd860 >> 0x20));
        FUN_08008ce4((int)uVar23,(int)((ulonglong)uVar23 >> 0x20),(int)uRam080cd868,
                     (int)((ulonglong)uRam080cd868 >> 0x20));
        fVar17 = (float)FUN_080090a8();
        fVar6 = fRam080cd874;
        iVar12 = _DAT_080cd870;
        if (_DAT_080cd870 <= (int)fVar17) {
          fVar17 = fRam080cd874;
        }
        if ((int)fVar17 < 0x3f800001) {
          fVar17 = 1.0;
        }
        uVar13 = VectorFloatToUnsigned(fRam080cd878 - fVar17,3);
        pcVar3[1] = (char)uVar13;
        fVar17 = (float)VectorUnsignedToFloat(uVar13 & 0xff,(byte)(uVar11 >> 0x16) & 3);
        iVar7 = FUN_080f7a1c();
        if (iVar7 == 0) {
          FUN_0800831c(&uStack_64,0x20);
          thunk_EXT_FUN_000bba84(&uStack_64,0x20);
          uStack_70 = FUN_08009020(*(undefined4 *)(pcVar3 + 8));
          uStack_68 = (uint)(byte)pcVar3[1];
          thunk_EXT_FUN_000bbc18(3,s__shrv_stress_hrv__f_stress__d_080cd8b0,&uStack_64);
        }
        else {
          fVar17 = (fVar17 / fRam080cd87c) * 25.0 - 6.25;
          if (iVar12 <= (int)fVar17) {
            fVar17 = fVar6;
          }
          if ((int)fVar17 < 0x3f800001) {
            fVar17 = 1.0;
          }
          FUN_0800831c(auStack_58,0x20);
          thunk_EXT_FUN_000bba84(auStack_58,0x20);
          uVar23 = FUN_08009020(fVar17);
          uStack_70 = FUN_08009020(*(undefined4 *)(pcVar3 + 8));
          uStack_68 = (uint)(byte)pcVar3[1];
          uStack_60 = uVar23;
          thunk_EXT_FUN_000bbc18(3,(char *)((int)(BADSPACEBASE *)0x0 + 0x80cd87e) + 2,auStack_58);
          uVar5 = VectorFloatToUnsigned(fVar17,3);
          pcVar3[1] = (char)uVar5;
        }
        pcVar3[2] = '\x01';
        if (*pcVar3 != -1) {
          *(ushort *)(pcVar3 + 6) = *(short *)(pcVar3 + 6) + (ushort)(byte)pcVar3[1];
          *pcVar3 = *pcVar3 + '\x01';
        }
        goto LAB_080cd7ca;
      }
      FUN_0800831c(&uStack_70,0x20);
      thunk_EXT_FUN_000bba84(&uStack_70,0x20);
      uVar5 = 2;
    }
    else {
      pcVar3[8] = '\0';
      pcVar3[9] = '\0';
      pcVar3[10] = -0x80;
      pcVar3[0xb] = -0x41;
      pcVar3[0xc] = '\0';
      pcVar3[0xd] = '\0';
      pcVar3[0xe] = -0x80;
      pcVar3[0xf] = -0x41;
      FUN_0800831c(&uStack_70,0x20);
      thunk_EXT_FUN_000bba84(&uStack_70,0x20);
      uVar5 = 1;
    }
    thunk_EXT_FUN_000bbc18(3,s__shrv_stress_err__d_080cd8d0,&uStack_70,uVar5);
    uStack_70 = CONCAT44(uStack_70._4_4_,(uint)uStack_70);
    uStack_60 = CONCAT44(uStack_60._4_4_,(undefined4)uStack_60);
  }
LAB_080cd7ca:
                    /* WARNING: Could not recover jumptable at 0x080cd7d4. Too many branches */
                    /* WARNING: Treating indirect jump as call */
  (*UNRECOVERED_JUMPTABLE)();
  return;
}


##### END hrv_stress #####
