// DVL_warning3 -- GTS2 NEWTON_W_4.4.1.1.fw, forced disasm + no-return fix

/* WARNING: Globals starting with '_' overlap smaller symbols at the same address */

void FUN_080f6750(undefined4 *param_1)

{
  uint uVar1;
  byte bVar2;
  int iVar3;
  float fVar4;
  int iVar5;
  int iVar6;
  int iVar7;
  int iVar8;
  float *pfVar9;
  undefined1 uVar10;
  undefined1 uVar11;
  uint in_fpscr;
  float fVar12;
  float fVar13;
  float fVar14;
  undefined1 auStack_40 [32];
  
  iVar5 = _DAT_080f68b0;
  fVar4 = fRam080f68ac;
  iVar3 = _DAT_080f68a8;
  if (*(char *)(_DAT_080f68a8 + 4) == '\x05') {
    iVar8 = (int)*(char *)(_DAT_080f68a8 + 5);
    iVar7 = 0;
    fVar12 = (float)VectorSignedToFloat(iVar8,(byte)(in_fpscr >> 0x16) & 3);
    fVar12 = *(float *)(_DAT_080f68a8 + 0x24) / fVar12;
    *(float *)(_DAT_080f68a8 + 0x24) = fVar12;
    uVar11 = *(undefined1 *)(iVar3 + 3);
    uVar10 = *(undefined1 *)(iVar3 + 2);
    fVar14 = fVar4;
    for (; iVar6 = _DAT_080f68b4, iVar7 < iVar8; iVar7 = (int)(short)((short)iVar7 + 1)) {
      pfVar9 = (float *)(iVar5 + iVar7 * 4);
      fVar13 = *pfVar9;
      uVar1 = in_fpscr & 0xfffffff | (uint)(fVar13 < fVar12) << 0x1f |
              (uint)(fVar13 == fVar12) << 0x1e;
      in_fpscr = uVar1 | (uint)(NAN(fVar13) || NAN(fVar12)) << 0x1c;
      bVar2 = (byte)(uVar1 >> 0x18);
      if ((bool)(bVar2 >> 6 & 1) || bVar2 >> 7 != ((byte)(in_fpscr >> 0x1c) & 1)) {
        fVar13 = fVar12 - fVar13;
      }
      else {
        fVar13 = fVar13 - fVar12;
      }
      *pfVar9 = fVar13;
      if (iVar6 < (int)fVar13) {
        uVar10 = 1;
      }
      if (_DAT_080f68b8 < (int)fVar13) {
        uVar11 = 1;
      }
      fVar14 = fVar14 + fVar13 * fVar13;
    }
    *(undefined1 *)(iVar3 + 3) = uVar11;
    *(undefined1 *)(iVar3 + 2) = uVar10;
    fVar12 = (float)VectorSignedToFloat(iVar8 + -1,(byte)(in_fpscr >> 0x16) & 3);
    fVar14 = (float)FUN_080aafda(fVar14 / fVar12);
    *(float *)(iVar3 + 0x28) = *(float *)(iVar3 + 0x28) + fVar14;
    *(char *)(iVar3 + 4) = *(char *)(iVar3 + 4) + '\x01';
    *(undefined1 *)(iVar3 + 5) = 0;
    *(float *)(iVar3 + 0x24) = fVar4;
  }
  if (*(char *)(iVar3 + 4) == '\x06') {
    if (*(char *)(iVar3 + 2) == '\0') {
      *(float *)(iVar3 + 0x2c) = *(float *)(iVar3 + 0x2c) + 1.0;
    }
    else {
      *(float *)(iVar3 + 0x2c) = fVar4;
    }
    if (*(char *)(iVar3 + 3) == '\0') {
      *(float *)(iVar3 + 0x30) = *(float *)(iVar3 + 0x30) + 1.0;
    }
    else {
      *(float *)(iVar3 + 0x30) = fVar4;
    }
    *param_1 = *(undefined4 *)(iVar3 + 0x2c);
    param_1[1] = *(undefined4 *)(iVar3 + 0x30);
    param_1[2] = *(undefined4 *)(iVar3 + 0x28);
  }
  else {
    FUN_0800831c(auStack_40,0x20);
    thunk_EXT_FUN_000bba84(auStack_40,0x20);
    thunk_EXT_FUN_000bbc18(2,0x80f68bc,auStack_40,(int)*(char *)(iVar3 + 4));
  }
  *(undefined1 *)(iVar3 + 6) = 0;
  *(float *)(iVar3 + 0x20) = fVar4;
  *(undefined1 *)(iVar3 + 5) = 0;
  *(float *)(iVar3 + 0x24) = fVar4;
  *(undefined1 *)(iVar3 + 2) = 0;
  *(undefined1 *)(iVar3 + 3) = 0;
  *(undefined1 *)(iVar3 + 4) = 0;
  *(float *)(iVar3 + 0x28) = fVar4;
  return;
}


